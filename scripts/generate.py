# -*- coding:utf-8 -*-
import argparse
import json
import os
import pickle as pkl
from tqdm import tqdm
from copy import deepcopy
from multiprocessing import Pool

import yaml
import torch

import hightopoflow.models as models
from hightopoflow.utils.config_utils import overwrite_values
from hightopoflow.data.converter.pdb_to_list_blocks import pdb_to_list_blocks
from hightopoflow.data.converter.list_blocks_to_pdb import list_blocks_to_pdb
from hightopoflow.data.format import VOCAB, Atom
from hightopoflow.data import create_dataloader, create_dataset
from hightopoflow.utils.logger import print_log
from hightopoflow.utils.random_seed import setup_seed
from hightopoflow.utils.const import sidechain_atoms
from hightopoflow.utils.checkpoint import load_model_checkpoint

def get_best_ckpt(ckpt_dir):
    with open(os.path.join(ckpt_dir, 'checkpoint', 'topk_map.txt'), 'r') as f:
        ls = f.readlines()
    ckpts = []
    for l in ls:
        k,v = l.strip().split(':', 1)
        k = float(k)
        v = v.split('/')[-1]
        ckpts.append((k,v))

    if not ckpts:
        raise ValueError(f'No checkpoints listed in {ckpt_dir!r}')
    # Trainer writes topk_map in best-to-worst order for both min/max metrics.
    best_ckpt = ckpts[0][1]
    return os.path.join(ckpt_dir, 'checkpoint', best_ckpt)

def to_device(data, device):
    if isinstance(data, dict):
        for key in data:
            data[key] = to_device(data[key], device)
    elif isinstance(data, list) or isinstance(data, tuple):
        res = [to_device(item, device) for item in data]
        data = type(data)(res)
    elif hasattr(data, 'to'):
        data = data.to(device)
    return data

def clamp_coord(coord):
    # some models (e.g. diffab) will output very large coordinates (absolute value >1000) which will corrupt the pdb file
    new_coord = []
    for val in coord:
        if abs(val) >= 1000:
            val = 0
        new_coord.append(val)
    return new_coord

def overwrite_blocks(blocks, seq=None, X=None):
    if seq is not None:
        assert len(blocks) == len(seq), f'{len(blocks)} {len(seq)}'
    new_blocks = []
    for i, block in enumerate(blocks):
        block = deepcopy(block)
        if seq is None:
            abrv = block.abrv
        else:
            abrv = VOCAB.symbol_to_abrv(seq[i])
            if block.abrv != abrv:
                if X is None:
                    block.units = [atom for atom in block.units if atom.name in VOCAB.backbone_atoms]
        if X is not None:
            coords = X[i]
            atoms = VOCAB.backbone_atoms + sidechain_atoms[VOCAB.abrv_to_symbol(abrv)]
            block.units = [
                Atom(atom_name, clamp_coord(coord), atom_name[0]) for atom_name, coord in zip(atoms, coords)
            ]
        block.abrv = abrv
        new_blocks.append(block)
    return new_blocks

def generate_wrapper(model, sample_opt={}):
    if isinstance(model, models.AutoEncoder):
        def wrapper(batch):
            X, S, ppls = model.test(batch['X'], batch['S'], batch['mask'], batch['position_ids'], batch['lengths'], batch['atom_mask'])
            return X, S, ppls
    elif isinstance(model, models.HighTopoFlow):
        # Prompt Flow Matching Enhanced (cyclic peptide conditions)
        def wrapper(batch):
            X, S, ppls = model.sample(
                batch['X'], batch['S'],
                batch['mask'],
                batch['position_ids'], batch['lengths'], batch['atom_mask'],
                prompt=batch.get('prompt', None),
                key_mask=batch.get('key_mask', None),
                L=batch.get('L', None),
                atom_gt=batch.get('atom_gt', None),
                sample_opt=sample_opt
            )
            return X, S, ppls
    elif isinstance(model, models.Prompt_LDMPepDesign):
        def wrapper(batch):
            X, S, ppls = model.sample(
                batch['X'], batch['S'], batch['mask'], batch['position_ids'],
                batch['lengths'], batch['atom_mask'], batch['atom_gt'],
                L=batch.get('L', None), sample_opt=sample_opt
            )
            return X, S, ppls
    elif isinstance(model, models.LDMPepDesign):
        def wrapper(batch):
            X, S, ppls = model.sample(batch['X'], batch['S'], batch['mask'], batch['position_ids'], batch['lengths'], batch['atom_mask'],
                                      L=batch['L'] if 'L' in batch else None, sample_opt=sample_opt)
            return X, S, ppls
    elif isinstance(model, (models.LFMPepDesign, models.LatentFlowModel)):
        # Flow Matching models (non-prompt)
        def wrapper(batch):
            X, S, ppls = model.sample(batch['X'], batch['S'], batch['mask'], batch['position_ids'], batch['lengths'], batch['atom_mask'],
                                      L=batch['L'] if 'L' in batch else None, sample_opt=sample_opt)
            return X, S, ppls
    else:
        raise NotImplementedError(f'Wrapper for {type(model)} not implemented')
    return wrapper

def get_inference_guidance_metadata(config, sample_opt=None):
    """Return the sampling values used for CFG reporting and naming."""
    if sample_opt is None:
        sample_opt = config.get('sample_opt', {})
    energy_func = sample_opt.get('energy_func', None)
    condition_type = (
        energy_func
        if isinstance(energy_func, str) and energy_func.startswith('condition')
        else None
    )
    return {
        'condition_type': condition_type,
        'cfg_weight': float(sample_opt.get('cfg_weight', 0.0)),
        'guidance_strength': config.get('guidance_strength', 1.0),
    }

def build_automatic_save_dir(
        condition_type, condition_name, cfg_weight,
        energy_func, energy_condition_name, energy_lambda, ckpt_version):
    """Build the pre-suffix result directory from actual sampling options."""
    if condition_type is not None and cfg_weight > 0:
        return f'./results/{condition_name}_{ckpt_version}_cfg{cfg_weight}'
    if energy_func:
        return (
            f'./results/{energy_condition_name}_{ckpt_version}_'
            f'lambda{int(energy_lambda)}'
        )
    return f'./results/unconditional_{ckpt_version}'

def build_guidance_run_metadata(
        condition_type, condition_name, cfg_weight, guidance_strength,
        condition_env):
    """Keep actual CFG settings separate from legacy/prompt guidance values."""
    return {
        'cfg_opt': {
            'condition_type': condition_type,
            'condition_name': condition_name,
            'cfg_weight': cfg_weight,
        },
        'guidance_opt': {
            'guidance_strength': guidance_strength,
        },
        'legacy_condition_env': condition_env,
    }

def save_data(
        _id, n,
        x_pkl_file, s_pkl_file, pmetric_pkl_file,
        ref_pdb, rec_chain, lig_chain, ref_save_dir, cand_save_dir,
        seq_only, struct_only, backbone_only
    ):

    X, S, pmetric = pkl.load(open(x_pkl_file, 'rb')), pkl.load(open(s_pkl_file, 'rb')), pkl.load(open(pmetric_pkl_file, 'rb'))
    os.remove(x_pkl_file), os.remove(s_pkl_file), os.remove(pmetric_pkl_file)
    if seq_only:
        X = None
    elif struct_only:
        S = None
    rec_blocks, lig_blocks = pdb_to_list_blocks(ref_pdb, selected_chains=[rec_chain, lig_chain])
    ref_pdb = os.path.join(ref_save_dir, _id + "_ref.pdb")
    list_blocks_to_pdb([rec_blocks, lig_blocks], [rec_chain, lig_chain], ref_pdb)
    # os.system(f'cp {ref_pdb} {os.path.join(ref_save_dir, _id + "_ref.pdb")}')
    ref_seq = ''.join([VOCAB.abrv_to_symbol(block.abrv) for block in lig_blocks])
    lig_blocks = overwrite_blocks(lig_blocks, S, X)
    gen_seq = ''.join([VOCAB.abrv_to_symbol(block.abrv) for block in lig_blocks])
    save_dir = os.path.join(cand_save_dir, _id)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    gen_pdb = os.path.join(save_dir, _id + f'_gen_{n}.pdb')
    list_blocks_to_pdb([rec_blocks, lig_blocks], [rec_chain, lig_chain], gen_pdb)

    return {
            'id': _id,
            'number': n,
            'gen_pdb': gen_pdb,
            'ref_pdb': ref_pdb,
            'pmetric': pmetric,
            'rec_chain': rec_chain,
            'lig_chain': lig_chain,
            'ref_seq': ref_seq,
            'gen_seq': gen_seq,
            'seq_only': seq_only,
            'struct_only': struct_only,
            'backbone_only': backbone_only
    }

def main(args, opt_args):
    config = yaml.safe_load(open(args.config, 'r'))
    config = overwrite_values(config, opt_args)
    struct_only = config.get('struct_only', False)
    seq_only = config.get('seq_only', False)
    assert not (seq_only and struct_only)
    backbone_only = config.get('backbone_only', False)
    # load model
    b_ckpt = args.ckpt if args.ckpt.endswith('.ckpt') else get_best_ckpt(args.ckpt)
    ckpt_dir = os.path.split(os.path.split(b_ckpt)[0])[0]
    print(f'Using checkpoint {b_ckpt}')
    model = load_model_checkpoint(
        b_ckpt,
        model_config=config.get('model'),
        map_location='cpu',
    )

    # Upgrade to Prompt model if needed (for cyclic peptide conditions)
    if config.get('use_prompt_model', False) and not isinstance(
            model, models.HighTopoFlow):
        raise ValueError(
            'use_prompt_model=true requires a HighTopoFlow '
            'checkpoint. Runtime __class__ mutation is no longer supported '
            'because it leaves Prompt/CFG layers uninitialized.'
        )

    device = torch.device('cpu' if args.gpu == -1 else f'cuda:{args.gpu}')
    model.to(device)
    model.eval()

    # Set consecutive distance statistics for cyclic peptide conditions
    # These values are standard peptide bond geometry parameters (N-C bond ~3.8 Å)
    # Directly set attributes to ensure they exist
    model.consec_dist_mean = 3.80
    model.consec_dist_std = 0.3
    print(f'Set consec_dist: mean=3.80, std=0.3')

    # adjust the strength of text guidance (only for diffusion-based models)
    if hasattr(model, 'diffusion'):
        model.diffusion.w = config.get('guidance_strength', 1.0)
        model.diffusion.CADS_sampler = config.get('CADS_sampler', False)
    # Flow Matching models don't need these settings

    # Get sample options for logging
    sample_opt = config.get('sample_opt', {})
    energy_func = sample_opt.get('energy_func', None)
    energy_lambda = sample_opt.get('energy_lambda', 0)
    lambda_schedule = sample_opt.get('lambda_schedule', 'constant')
    energy_steps = sample_opt.get('energy_steps', 1)
    num_steps = sample_opt.get('num_steps', 100)    

    # Keep Prompt/energy guidance strength separate from CFG velocity mixing.
    guidance_strength = config.get('guidance_strength', 1.0)
    guidance_metadata = get_inference_guidance_metadata(config, sample_opt)
    cfg_weight = guidance_metadata['cfg_weight']
    condition_type = guidance_metadata['condition_type']
    cfg_condition = int(os.environ.get('CONDITION', 0))

    sample_opt['pbar'] = False

    # Legacy CONDITION is retained only for transparent logging.
    cfg_condition_map = {
        0: 'none',
        1: 'stapled',
        2: 'head_to_tail',
        3: 'disulfide',
        4: 'bicycle',
    }
    cfg_condition_name = cfg_condition_map.get(cfg_condition, 'unknown')

    eg_condition_map = {
        None: 'none',
        'condition1': 'stapled',
        'condition2': 'head_to_tail',
        'condition3': 'disulfide',
        'condition4': 'bicycle',
        'default': 'latent_geometry',
    }
    eg_condition_name = eg_condition_map.get(energy_func, str(energy_func))
    condition_name = eg_condition_name if condition_type is not None else 'none'

    print(f'='*60)
    print(f'Sampling Configuration:')
    print(f'  [CFG] condition_type={condition_type}, cfg_weight={cfg_weight}')
    print(f'  [Guidance] guidance_strength={guidance_strength}')
    if cfg_condition > 0:
        print(
            f'  [Legacy] CONDITION={cfg_condition} ({cfg_condition_name}); '
            'actual condition_type is taken from sample_opt.energy_func'
        )
    print(f'  [EG]  energy_func={energy_func} ({eg_condition_name}), lambda={energy_lambda}')
    print(f'  lambda_schedule: {lambda_schedule}')
    print(f'  energy_steps: {energy_steps}')
    print(f'  num_steps: {num_steps}')
    print(f'='*60)

    # load data
    _, _, test_set = create_dataset(config['dataset'])
    test_loader = create_dataloader(test_set, config['dataloader'])

    import re
    ckpt_basename = os.path.basename(b_ckpt)
    ckpt_match = re.search(r'epoch(\d+)_step(\d+)', ckpt_basename)
    if ckpt_match:
        ckpt_epoch = ckpt_match.group(1)
        ckpt_step = ckpt_match.group(2)
        ckpt_version = f'e{ckpt_epoch}'  
    else:
        
        ckpt_epoch = 'unknown'
        ckpt_step = 'unknown'
        ckpt_version = ckpt_basename.replace('.ckpt', '')

    from datetime import datetime
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    if args.save_dir is not None:
        save_dir = args.save_dir
    elif 'save_dir' in config:
        save_dir = config['save_dir']
    else:
        
        # ./results/{condition}_{ckpt_version}_{cfg_w}_{timestamp}

        save_dir = build_automatic_save_dir(
            condition_type=condition_type,
            condition_name=condition_name,
            cfg_weight=cfg_weight,
            energy_func=energy_func,
            energy_condition_name=eg_condition_name,
            energy_lambda=energy_lambda,
            ckpt_version=ckpt_version,
        )

        if guidance_strength != 1.0 and condition_type is None:
            save_dir += f'_gs{guidance_strength}'
        if lambda_schedule != 'constant':
            schedule_abbr = {'decrease': 'dec', 'increase': 'inc', 'cosine': 'cos', 'warmup': 'warm'}
            save_dir += f'_{schedule_abbr.get(lambda_schedule, lambda_schedule)}'
        if energy_steps != 1:
            save_dir += f'_es{energy_steps}'
        if num_steps != 100:
            save_dir += f'_steps{num_steps}'

        save_dir += f'_{timestamp}'

    save_dir = save_dir.replace('{timestamp}', timestamp)
    save_dir = save_dir.replace('{date}', datetime.now().strftime('%Y%m%d'))
    save_dir = save_dir.replace('{time}', datetime.now().strftime('%H%M%S'))
    
    save_dir = save_dir.replace('{epoch}', ckpt_epoch)
    save_dir = save_dir.replace('{step}', ckpt_step)
    save_dir = save_dir.replace('{ckpt}', ckpt_version)

    if '{auto}' in save_dir or config.get('auto_increment_dir', False):
        save_dir = save_dir.replace('{auto}', '')
        base_dir = save_dir
        run_id = 1
        while os.path.exists(f"{base_dir}_run{run_id}"):
            run_id += 1
        save_dir = f"{base_dir}_run{run_id}"

    if os.path.exists(save_dir) and args.save_dir is None and 'save_dir' not in config:
        save_dir = f"{save_dir}_{timestamp}"

    print(f'Results will be saved to: {save_dir}')

    ref_save_dir = os.path.join(save_dir, 'references')
    cand_save_dir = os.path.join(save_dir, 'candidates')
    for directory in [ref_save_dir, cand_save_dir]:
        if not os.path.exists(directory):
            os.makedirs(directory)

    run_config = {
        'timestamp': timestamp,
        'checkpoint': b_ckpt,
        'checkpoint_epoch': ckpt_epoch,
        'checkpoint_step': ckpt_step,
        'config_file': args.config,
        **build_guidance_run_metadata(
            condition_type=condition_type,
            condition_name=condition_name,
            cfg_weight=cfg_weight,
            guidance_strength=guidance_strength,
            condition_env=cfg_condition,
        ),
        'eg_opt': {
            'energy_func': energy_func,
            'condition_name': eg_condition_name,
            'energy_lambda': energy_lambda,
            'lambda_schedule': lambda_schedule,
            'energy_steps': energy_steps,
        },
        'sample_opt': {
            'num_steps': num_steps,
        },
        'n_samples': config.get('n_samples', 1),
        'dataset': config.get('dataset', {}).get('test', {}).get('mmap_dir', 'unknown'),
    }
    with open(os.path.join(save_dir, 'run_config.yaml'), 'w') as f:
        yaml.dump(run_config, f, default_flow_style=False, allow_unicode=True)
    print(f'Run config saved to: {os.path.join(save_dir, "run_config.yaml")}')

    fout = open(os.path.join(save_dir, 'results.jsonl'), 'w')
    item_idx = 0

    # multiprocessing
    pool = Pool(args.n_cpu)

    n_samples = config.get('n_samples', 1)

    pbar = tqdm(total=n_samples)
    for n in range(n_samples):
        item_idx = 0
        with torch.no_grad():
            for batch in test_loader:
                batch = to_device(batch, device)
                batch_X, batch_S, batch_pmetric = generate_wrapper(model, deepcopy(sample_opt))(batch)

                # parallel
                inputs = []
                for X, S, pmetric in zip(batch_X, batch_S, batch_pmetric):
                    _id, ref_pdb, rec_chain, lig_chain = test_set.get_summary(item_idx)
                    # save temporary pickle file
                    x_pkl_file = os.path.join(save_dir, _id + f'_gen_{n}_X.pkl')
                    pkl.dump(X, open(x_pkl_file, 'wb'))
                    s_pkl_file = os.path.join(save_dir, _id + f'_gen_{n}_S.pkl')
                    pkl.dump(S, open(s_pkl_file, 'wb'))
                    pmetric_pkl_file = os.path.join(save_dir, _id + f'_gen_{n}_pmetric.pkl')
                    pkl.dump(pmetric, open(pmetric_pkl_file, 'wb'))
                    inputs.append((
                        _id, n,
                        x_pkl_file, s_pkl_file, pmetric_pkl_file,
                        ref_pdb, rec_chain, lig_chain, ref_save_dir, cand_save_dir,
                        seq_only, struct_only, backbone_only
                    ))
                    item_idx += 1

                results = pool.starmap(save_data, inputs)
                for result in results:
                    fout.write(json.dumps(result) + '\n')

        pbar.update(1)

    fout.close()

def parse():
    parser = argparse.ArgumentParser(description='Generate peptides given epitopes')
    parser.add_argument('--config', type=str, required=True, help='Path to the test configuration')
    parser.add_argument('--ckpt', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--save_dir', type=str, default=None, help='Directory to save generated peptides')

    parser.add_argument('--gpu', type=int, default=0, help='GPU to use, -1 for cpu')
    parser.add_argument('--n_cpu', type=int, default=4, help='Number of CPU to use (for parallelly saving the generated results)')
    return parser.parse_known_args()

if __name__ == '__main__':
    args, opt_args = parse()
    print_log(f'Overwritting args: {opt_args}')
    setup_seed(12)
    main(args, opt_args)
