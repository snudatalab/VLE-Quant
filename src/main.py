import argparse
import os
import random
import time
import numpy as np

import torch

from quant import apply_quant, build_quant_model, get_quantizer_states, load_quantizer_states, vle_quant_finetune
from eval import eval
from utils import (
    DEFAULT_DATASETS, MODEL_ZOO, 
    seed_everything, build_model, get_preprocess, 
    get_calibration_data, save_results_to_csv
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache')

# Available quantization methods
QUANT_METHODS = ['repq-vit', 'rtn', 'optq', 'erq', 'adalog']


def parse_args():
    parser = argparse.ArgumentParser(description='VLE-Quant')
    
    # Model arguments
    parser.add_argument('--backbone', type=str, default='clip_base_16', choices=list(MODEL_ZOO.keys()))
    parser.add_argument('--datasets', type=str, nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--root_path', type=str, default='/data2/pv/datasets/images/')
    
    # Quantization arguments
    parser.add_argument('--quant', type=str, default='repq-vit',
                        choices=QUANT_METHODS)
    parser.add_argument('--w_bits', type=int, default=4)
    parser.add_argument('--a_bits', type=int, default=4)
    parser.add_argument('--erq_coe', type=float, default=10000.0)
    parser.add_argument('--erq_lam', type=float, default=1)
    parser.add_argument('--erq_aqer_capture_batches', type=int, default=1)
    parser.add_argument('--erq_wqer_capture_batches', type=int, default=1)
    parser.add_argument('--adalog_eq_n', type=int, default=10)
    parser.add_argument('--adalog_shift_init', type=float, default=0.17)
    
    # Data loading arguments
    parser.add_argument('--calib_dataset', type=str, default='vle_calib')
    parser.add_argument('--calib_batchsize', type=int, default=32)
    parser.add_argument('--calib_datasize', type=int, default=1024)
    parser.add_argument('--val_batchsize', type=int, default=200)
    parser.add_argument('--num_workers', type=int, default=16)
    
    # Other arguments
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--calib_seed', type=int, default=None)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--no_fast', action='store_true')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--output_csv', type=str, default='results.csv')
    parser.add_argument('--force', action='store_true', default=False)
    
    # VLE-Quant fine-tuning arguments
    parser.add_argument('--vle_quant', action='store_true', default=False)
    parser.add_argument('--vle_epochs', type=int, default=30)
    parser.add_argument('--vle_lr', type=float, default=1e-5)
    parser.add_argument('--vle_wd', type=float, default=0.0)
    parser.add_argument('--vle_alpha', type=float, default=1.0)
    parser.add_argument('--vle_beta', type=float, default=1.0)
    parser.add_argument('--vle_temperature', type=float, default=0.07)
    parser.add_argument('--vle_gamma', type=float, default=0.0)
    
    args = parser.parse_args()
    args.use_fast = not args.no_fast
    return args


def main():
    args = parse_args()
    
    print("=" * 60)
    print("CLIP Vision Encoder Quantization")
    print("=" * 60)
    print(f"Model: {args.backbone}")
    print(f"Quantization method: {args.quant}")
    print(f"Weight bits: {args.w_bits}, Activation bits: {args.a_bits}")
    skip_quantization = args.w_bits >= 32 and args.a_bits >= 32
    if not skip_quantization:
        calib_seed_display = args.calib_seed if args.calib_seed is not None else args.seed
        print(f"Calib data: {args.calib_dataset}, Calib seed: {calib_seed_display}")
    if args.vle_quant:
        print(f"VLE-Quant: epochs={args.vle_epochs}, lr={args.vle_lr}, wd={args.vle_wd}, "
              f"alpha={args.vle_alpha}, beta={args.vle_beta}, gamma={args.vle_gamma}, temp={args.vle_temperature}")
    else:
        print("VLE-Quant: disabled")
    print("=" * 60)
    
    seed_everything(args.seed)
    
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    
    timings = {'preprocess': 0.0, 'calib_data': 0.0, 'quant': 0.0, 'vle_quant': 0.0, 'eval': 0.0}
    t_start = time.time()
    
    backbone = args.backbone
    model_id, input_size, model_type = MODEL_ZOO[backbone]
    
    print(f"\n[INFO] Loading {model_type.upper()} model: {model_id}")
    model, processor = build_model(model_id, model_type, device, args.use_fast)
    
    preprocess = get_preprocess(model_type, input_size)
    
    timings['preprocess'] = time.time() - t_start
    
    if skip_quantization:
        print("\n[INFO] w_bits >= 32 and a_bits >= 32: Skipping quantization (full precision)")
        q_model = model
        fp_model = None
    else:
        if args.vle_quant:
            import copy
            fp_model = copy.deepcopy(model)
            fp_model.eval()
        else:
            fp_model = None
        
        calib_seed = args.calib_seed if args.calib_seed is not None else args.seed
        calib_cache_dir = os.path.join(CACHE_DIR, 'calib_data')
        os.makedirs(calib_cache_dir, exist_ok=True)
        calib_cache_name = f"{backbone}_{args.calib_dataset}_seed{calib_seed}_n{args.calib_datasize}.pt"
        calib_cache_path = os.path.join(calib_cache_dir, calib_cache_name)
        
        t_start = time.time()
        if os.path.exists(calib_cache_path):
            print(f"\n[INFO] Loading calibration data from cache: {calib_cache_name}")
            cache = torch.load(calib_cache_path, map_location=device, weights_only=False)
            calib_data = cache['calib_data']
            calib_classnames = cache['calib_classnames']
            calib_datasets = cache['calib_datasets']
        else:
            print("\n[INFO] Getting calibration data...")
            calib_data, calib_classnames, calib_datasets = get_calibration_data(
                args, preprocess, device, input_size=input_size,
                model=model, model_type=model_type
            )
            torch.save({
                'calib_data': calib_data,
                'calib_classnames': calib_classnames,
                'calib_datasets': calib_datasets,
            }, calib_cache_path)
            print(f"  [INFO] Cached calibration data to: cache/calib_data/{calib_cache_name}")
        if args.verbose:
            print(f"  [DEBUG] Calibration data shape: {calib_data.shape}")
            if calib_classnames:
                print(f"  [DEBUG] Calibration classnames: {calib_classnames[:5]}...")
        timings['calib_data'] = time.time() - t_start
        
        quant_cache_dir = os.path.join(CACHE_DIR, 'quant_model')
        os.makedirs(quant_cache_dir, exist_ok=True)
        
        quant_suffix = ""
        if args.quant == 'erq':
            quant_suffix = f"_coe{args.erq_coe}"
            if hasattr(args, "erq_wqer_iters"):
                quant_suffix += f"_iters{args.erq_wqer_iters}"
            quant_suffix += f"_aqb{args.erq_aqer_capture_batches}_wqb{args.erq_wqer_capture_batches}"
            if getattr(args, "erq_split_quantization", False):
                quant_suffix += "_split"
        elif args.quant == 'adalog':
            quant_suffix = f"_eq_n{args.adalog_eq_n}"
                
        quant_cache_name = (f"{backbone}_{args.calib_dataset}_seed{calib_seed}_n{args.calib_datasize}"
                            f"_{args.quant}{quant_suffix}_w{args.w_bits}a{args.a_bits}_bs{args.calib_batchsize}.pt")
        quant_cache_path = os.path.join(quant_cache_dir, quant_cache_name)
        if args.force and os.path.exists(quant_cache_path):
            print(f"\n[INFO] --force enabled: removing quantized-model cache: {quant_cache_name}")
            os.remove(quant_cache_path)
        
        t_start = time.time()
        if os.path.exists(quant_cache_path):
            print(f"\n[INFO] Loading quantized model from cache: {quant_cache_name}")
            q_model = build_quant_model(args, model, device)
            cache = torch.load(quant_cache_path, map_location=device, weights_only=False)
            q_model.load_state_dict(cache['state_dict'])
            load_quantizer_states(q_model, cache['quantizer_states'], device)
            q_model.eval()
        else:
            print("\n[INFO] Applying quantization...")
            q_model = apply_quant(args, model, calib_data, device, model_type)
            torch.save({
                'state_dict': q_model.state_dict(),
                'quantizer_states': get_quantizer_states(q_model),
            }, quant_cache_path)
            print(f"  [INFO] Cached quantized model to: cache/quant_model/{quant_cache_name}")
        timings['quant'] = time.time() - t_start
        
        vle_final_losses = None
        if args.vle_quant:
            t_start = time.time()
            q_model, vle_final_losses = vle_quant_finetune(
                args, q_model, fp_model, calib_data, calib_classnames, calib_datasets,
                processor, device, model_type
            )
            timings['vle_quant'] = time.time() - t_start
    
    print("\n[INFO] Evaluating quantized model...")
    t_start = time.time()
    accs = eval(q_model, processor, preprocess, args.datasets, args.root_path, device, model_type)
    timings['eval'] = time.time() - t_start
    
    print("\n" + "=" * 60)
    print(f"Results: {model_type.upper()}/{backbone}")
    print(f"Quantization: W{args.w_bits}A{args.a_bits} ({args.quant})")
    if not skip_quantization:
        print(f"Calibration: {args.calib_dataset}")
    print("=" * 60)
    for cur_dataset_name in accs.keys():
        print(f"{cur_dataset_name}: {accs[cur_dataset_name]:.2f}%")
    
    avg_acc = sum(accs.values()) / len(accs)
    print("-" * 60)
    print(f"Average: {avg_acc:.2f}%")
    print("=" * 60)
    
    print("\n" + "=" * 60)
    print("Timing Summary")
    print("=" * 60)
    total_time = sum(timings.values())
    for stage, t in timings.items():
        if t > 0:
            print(f"{stage}: {t:.2f}s")
    print("-" * 60)
    print(f"Total: {total_time:.2f}s")
    print("=" * 60)
    
    vle_quant_params = None
    if args.vle_quant and not skip_quantization:
        vle_quant_params = {
            'epochs': args.vle_epochs,
            'lr': args.vle_lr,
            'wd': args.vle_wd,
            'alpha': args.vle_alpha,
            'beta': args.vle_beta,
            'temperature': args.vle_temperature,
            'gamma': args.vle_gamma
        }
    
    save_results_to_csv(
        model_type=model_type,
        backbone=backbone,
        w_bits=args.w_bits,
        a_bits=args.a_bits,
        calib_dataset=args.calib_dataset if not skip_quantization else '-',
        seed=(args.calib_seed if args.calib_seed is not None else args.seed) if not skip_quantization else None,
        accs=accs,
        avg_acc=avg_acc,
        csv_path=args.output_csv,
        quant_method=(args.quant + '+vle_quant' if args.vle_quant else args.quant) if not skip_quantization else None,
        timings=timings,
        vle_quant_params=vle_quant_params,
        vle_final_losses=vle_final_losses,
        calib_batchsize=args.calib_batchsize if not skip_quantization else None,
        calib_datasize=args.calib_datasize if not skip_quantization else None
    )


if __name__ == '__main__':
    main()
