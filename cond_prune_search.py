import argparse
import random
import os
import copy
import time

import numpy as np
from sympy.physics.units import stefan
from tqdm import trange
from typing import List, Optional
from scipy.stats import norm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import random
from model import ParetoSetModel
from tqdm import tqdm
from lhs import lhs
from pymoo.indicators.hv import HV
from mobo.surrogate_model import GaussianProcess
from utils import Max_HyperVolume
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from scipy.stats import qmc
# try:
#     import wandb
#
#     has_wandb = True
# except ModuleNotFoundError:
#     has_wandb = False

from src.data_utils import get_data
from src.common_utils import fix_seed
from src.model_utils import (
    get_layers,
    get_attn_layer_name,
    get_mlp_layer_name,
    make_dummy_forward,
    dummy_initialize,
    restore_forward,
)
from src.metrics import compute_perplexity, compute_kl_div



# check if only blocks are dropped that are allowed to be dropped
def is_valid_state(removed_state, legal_to_drop):
    for subblock_type in ["attn", "mlp"]:
        for i in range(len(legal_to_drop[subblock_type])):
            if not legal_to_drop[subblock_type][i] and removed_state[subblock_type][i]:
                return False
    return True


def map_value(value, mapping_range):

    value = max(0, min(value, 1))
    step = 1.0 / (mapping_range - 1)
    mapped_value = int(round(value / step))

    return mapped_value - (mapping_range // 2)


def process_inarr(inarr):
    mapped_inarr = []
    # 逐个映射数组中的值
    for i in range(len(inarr)):
        # 映射到 [-8, -7, ..., 7, 8]
        mapped_inarr.append(map_value(inarr[i], 17))
    return mapped_inarr


def load_states(model, layers, removed_state, drop_two_consecutive):
    removed_state = copy.deepcopy(removed_state)
    if drop_two_consecutive:  # decompress: duplicate every entry
        removed_state["attn"] = [removed_state["attn"][i // 2] for i in range(2 * len(removed_state["attn"]))]
        removed_state["mlp"] = [removed_state["mlp"][i // 2] for i in range(2 * len(removed_state["mlp"]))]

    for subblock_type in ["attn", "mlp"]:
        for j in range(len(removed_state[subblock_type])):
            if subblock_type == "attn":
                subblock = getattr(layers[j], get_attn_layer_name(model))
            else:
                subblock = getattr(layers[j], get_mlp_layer_name(model))
            if removed_state[subblock_type][j]:
                make_dummy_forward(subblock, subblock_type)
            else:
                restore_forward(subblock)

def load_layers(model: AutoModelForCausalLM, layer_names: List[str], new_state: List[int], sparse_weights_path: str):
    assert hasattr(model, "state")
    for layer_name, new_level, old_level in zip(layer_names, new_state, model.state):
        if new_level != old_level:
            layer = model.get_submodule(layer_name)
            layer.weight.data = torch.load(
                os.path.join(sparse_weights_path, layer_name, f"{int(new_level)}.pth"), map_location=layer.weight.device
            ).to(layer.weight.dtype)
    # Update model state
    model.state = new_state

def compute_fitness(model, data, fitness_fn, invert_fitness, target_logits: Optional[torch.Tensor] = None) -> float:
    sign = 1
    if invert_fitness:
        sign = -1

    if fitness_fn == "ppl":
        return sign * compute_perplexity(model, data)
    else:
        return sign * compute_kl_div(model, data, target_logits)

def evaluate_fitness(
        model,
        layer_names,
        sparse_weights_path: str,
        candidates,
        calibration_data,
        num_tokens: int,
        fitness_fn: str = "ppl",
        target_logits: Optional[List[torch.Tensor]] = None,
):
    calibration_minibatch = []
    minibatch_ids = []
    target_logits_minibatch = []
    tokens_used = 0
    while tokens_used < num_tokens:  # generate minibatch with exactly num_tokens tokens
        minibatch_id = random.randint(0, len(calibration_data) - 1)
        if minibatch_id in minibatch_ids:  # avoid duplicates
            continue
        minibatch_ids.append(minibatch_id)
        if tokens_used + calibration_data[minibatch_id].shape[1] > num_tokens:
            calibration_minibatch.append(calibration_data[minibatch_id][:, : num_tokens - tokens_used])
            if fitness_fn == "kl":
                target_logits_minibatch.append(target_logits[minibatch_id][:, : num_tokens - tokens_used])
            tokens_used = num_tokens
        else:
            calibration_minibatch.append(calibration_data[minibatch_id])
            if fitness_fn == "kl":
                target_logits_minibatch.append(target_logits[minibatch_id])
            tokens_used += calibration_data[minibatch_id].shape[1]

    if len(target_logits_minibatch) == 0:
        target_logits_minibatch = None

    fitnesses = []
    for idx in tqdm(range(len(candidates)), desc="Evaluating"):
        load_layers(model, layer_names, candidates[idx], sparse_weights_path)
        fitness = compute_fitness(model, calibration_minibatch, fitness_fn, False, target_logits_minibatch)
        fitnesses.append(fitness)
    return fitnesses

def selection(
    model,
    layers,
    candidates,
    num_survive: int,
    calibration_data,
    num_tokens: int,
    drop_two_consecutive: bool,
    invert_fitness: bool,
    fitness_fn: str = "ppl",
    target_logits: Optional[List[torch.Tensor]] = None,
):
    calibration_minibatch = []
    minibatch_ids = []
    target_logits_minibatch = []
    tokens_used = 0
    while tokens_used < num_tokens:  # generate minibatch with exactly num_tokens tokens
        minibatch_id = random.randint(0, len(calibration_data) - 1)
        if minibatch_id in minibatch_ids:  # avoid duplicates
            continue
        minibatch_ids.append(minibatch_id)
        if tokens_used + calibration_data[minibatch_id].shape[1] > num_tokens:
            calibration_minibatch.append(calibration_data[minibatch_id][:, : num_tokens - tokens_used])
            if fitness_fn == "kl":
                target_logits_minibatch.append(target_logits[minibatch_id][:, : num_tokens - tokens_used])
            tokens_used = num_tokens
        else:
            calibration_minibatch.append(calibration_data[minibatch_id])
            if fitness_fn == "kl":
                target_logits_minibatch.append(target_logits[minibatch_id])
            tokens_used += calibration_data[minibatch_id].shape[1]

    if len(target_logits_minibatch) == 0:
        target_logits_minibatch = None
    fitnesses = []
    for candidate in candidates:
        load_states(model, layers, candidate, drop_two_consecutive)
        fitness = compute_fitness(model, calibration_minibatch, fitness_fn, invert_fitness, target_logits_minibatch)
        fitnesses.append(fitness)
    # Keep only best
    best_ids = np.argsort(fitnesses)[:num_survive]
    return [candidates[i] for i in best_ids], [fitnesses[i] for i in best_ids]


def parse_args():
    parser = argparse.ArgumentParser()
    # Model params
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        required=True,
        help="The name or path to the model being pruned",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=None,
        help="The name or path to the tokenizer. By default use model tokenizer.",
    )
    # Data params
    parser.add_argument(
        "--calibration_data",
        type=str,
        required=True,
        help="The name or dataset or path used for calibration.",
    )
    parser.add_argument("--calibration_tokens", type=int, required=True, help="Number of tokens for calibration.")
    parser.add_argument(
        "--calibration_sequence_length", type=int, required=True, help="Length of calibration sequences."
    )
    parser.add_argument(
        "--eval_datasets",
        nargs="+",
        type=str,
        default=["fineweb_edu", "wikitext2", "c4"],
        help="Datasets used for evaluation",
    )
    parser.add_argument("--no_eval", action="store_true", help="Whether to skip evaluation")
    parser.add_argument("--eval_every", default=1, type=int, help="Eval every # generations.")
    parser.add_argument("--eval_tokens", default=524288, type=int, help="Number of tokens for evaluation.")
    parser.add_argument("--eval_sequence_length", default=None, type=int, help="Length of evaluation sequences.")
    # Sparsification params
    parser.add_argument("--pref_bs", type=int, default=32, required=True)
    parser.add_argument("--coef", type=float, default=0.5, required=True, help="Fraction of layers to drop.")
    parser.add_argument("--n_steps", type=int, default=1000, required=True, help="Fraction of layers to drop.")
    # Logging params
    parser.add_argument("--log_wandb", default=False, action="store_true", help="Whether to log to W&B")
    # Evolutionary Search params
    parser.add_argument("--fitness_fn", choices=["ppl", "kl"], default="kl", help="Fitness function.")
    parser.add_argument("--acq", choices=["pi", "ei", 'lcb', 'ucb'], default="lcb")
    parser.add_argument("--generations", required=True, type=int, help="Number of generations in evolutionary search")
    parser.add_argument("--offspring", type=int, required=True, help="Number of offspring generated in each generation")
    parser.add_argument("--population_size", type=int, default=1, help="Population size in evolutionary search")
    parser.add_argument(
        "--initially_generated",
        type=int,
        required=True,
        help="Number of search points generated in the beginning; fittest are selected for the initial population",
    )
    parser.add_argument(
        "--initial_tokens",
        type=int,
        required=True,
        help="Number of calibration tokens used for the initial generation",
    )
    parser.add_argument(
        "--survivors_per_selection",
        type=int,
        nargs="+",
        required=True,
        help="Number of survivors after each stage of selection",
    )
    parser.add_argument(
        "--tokens_per_selection",
        type=int,
        nargs="+",
        required=True,
        help="Number of calibration tokens at each stage of selection",
    )
    parser.add_argument("--sparse_weights_path", type=str, required=True, help="Path to sparse weights")
    # Evolutionary Search ablation params
    parser.add_argument(
        "--invert_fitness", action="store_true", help="Whether to invert the fitness function (search for worst)"
    )
    parser.add_argument("--max_mutations", type=int, default=3, help="Maximum number of mutations in offspring")
    parser.add_argument(
        "--legal_to_drop_path",
        type=str,
        default=None,
        help="Path to legal_to_drop file. A block can only be dropped if it is dropped in legal_to_drop configuration.",
    )
    parser.add_argument("--drop_entire_block", action="store_true", help="Whether to drop entire block (attn+mlp).")
    parser.add_argument(
        "--drop_two_consecutive",
        action="store_true",
        help="Only drop pairs of consecutive blocks (first and second, third and fourth,...). Can only be set when entire blocks are dropped.",
    )
    parser.add_argument("--drop_config_dir", type=str, help="Where to save layer drop config.")
    # Misc params
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "float32", "bfloat16"],
        help="dtype to load the model.",
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default=None,
        choices=["eager", "sdpa", "flash_attention_2"],
        help="Attention implementation: eager, sdpa, or flash_attention_2",
    )
    parser.add_argument("--use_fast_tokenizer", action="store_true", help="Whether to use fast tokenizer.")
    parser.add_argument("--seed", default=0, type=int, help="Random seed.")
    # Save params
    parser.add_argument("--save_dir", type=str, help="Where to save sparse model.")

    args = parser.parse_args()
    return args

def main():
    args = parse_args()
    # Sanity checks
    assert len(args.survivors_per_selection) == len(
        args.tokens_per_selection
    ), "Lists for selection survivors and tokens must have same length"
    assert args.survivors_per_selection[-1] == args.population_size, "Last stage should have population_size survivor"
    if args.drop_two_consecutive:
        assert args.drop_entire_block, "Can't drop two consecutive without dropping entire block"
        assert args.legal_to_drop_path == None, "Not implemented"
    # Get device and dtype
    assert torch.cuda.is_available()
    print(args.generations)
    device = f"cuda"
    dtype = getattr(torch, args.dtype)
    # Fix seed
    fix_seed(args.seed)
    # Init W&B logger
    # if args.log_wandb:
    #     assert has_wandb, "`wandb` not installed, try pip install `wandb`"
    #     wandb.init(config=args)
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        device_map="auto",
        low_cpu_mem_usage=True,
        torch_dtype=dtype,
        attn_implementation=args.attn_implementation,
        trust_remote_code=True,
    )
    print(model.config.model_type)
    print(model)
    model.config.use_cache = False  # do not use cache
    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_name or args.model_name_or_path, use_fast=args.use_fast_tokenizer
    )
    # Load calibration data
    args.calibration_sequence_length = args.calibration_sequence_length or min(
        model.config.max_position_embeddings, 8192
    )
    calibration_data = get_data(
        args.calibration_data,
        args.calibration_tokens,
        args.calibration_sequence_length,
        tokenizer,
        train=True,
    )
    # Load evaluation data
    args.eval_sequence_length = args.eval_sequence_length or min(model.config.max_position_embeddings, 8192)
    eval_datasets = []
    for eval_dataset_name in args.eval_datasets:
        eval_datasets.append(
            get_data(
                eval_dataset_name,
                args.eval_tokens,  # ignored for WikiText2 and C4
                args.eval_sequence_length,
                tokenizer,
                train=False,
            )
        )

    target_logits = []

    if args.fitness_fn == "kl":
        # Compute target logits (calibration)
        for i in trange(0, len(calibration_data), desc="Computing target logits (calib)", leave=False):
            with torch.no_grad():
                target_logits.append(model(calibration_data[i].to(device)).logits.cpu())
    layer_names = []
    for layer_name in sorted(os.listdir(args.sparse_weights_path)):
        if os.path.isdir(os.path.join(args.sparse_weights_path, layer_name)):
            layer_names.append(layer_name)
    model.state = [None] * len(layer_names)
    total_blocks = len(layer_names)

    initial_population_candidates = (
        []
    )
    initial_population_candidates_prob = (
        []
    )
    # sampler = qmc.Sobol(d=total_blocks)
    sampler = qmc.Sobol(d=total_blocks, scramble=False, seed=args.seed)
    x_init = sampler.random(n=args.initially_generated)
    # x_init = lhs(total_blocks, args.initially_generated)
    # for x_idx in range(len(x_init)):
    #     if process_inarr(x_init[x_idx]) in initial_population_candidates:  # avoid duplicates
    #         continue
    #     initial_population_candidates.append(process_inarr(x_init[x_idx]))
    for x_idx in range(len(x_init)):
        collected_sample = []
        sparty_ratio = random.uniform(0, 1) #0.6 * (0.1 + x_idx/total_blocks)
        for ind in range(total_blocks):
            compare = random.uniform(0, 1)
            if compare >= sparty_ratio:
                collected_sample.append(compare)
            else:
                collected_sample.append(sparty_ratio)

        if process_inarr(collected_sample) in initial_population_candidates:  # avoid duplicates
            continue
        initial_population_candidates.append(process_inarr(collected_sample))
        initial_population_candidates_prob.append(collected_sample)
    train_fitnesses = evaluate_fitness(
            model=model,
            layer_names=layer_names,
            sparse_weights_path=args.sparse_weights_path,
            candidates=initial_population_candidates,
            calibration_data=calibration_data,
            num_tokens=args.initial_tokens,
            fitness_fn=args.fitness_fn,
            target_logits=target_logits)
    log_dict = {}
    # Define Pareto set model
    coef_lcb = args.coef
    acq = args.acq
    n_pref_update = args.pref_bs
    n_steps = args.n_steps
    refer_point = [50, 1]
    n_sample = args.offspring
    max_hv = Max_HyperVolume(object_number=2)
    z = torch.zeros(2).to(device)
    best_hv = 0
    # collected init data for training Gaussian process
    init_train_seq = []
    init_train_objs = []
    Compress_max = 16 * len(layer_names)
    Compress_term = 8 * len(layer_names)
    for idx, ind in enumerate(initial_population_candidates):
        init_train_seq.append(initial_population_candidates_prob[idx])
        _fitness = train_fitnesses[idx]
        _compress_ratio =  1 - (Compress_term+ sum(ind)) / Compress_max
        init_train_objs.append([_fitness, _compress_ratio])
    print(init_train_objs)
    init_train_seq = np.array(init_train_seq)
    init_train_objs = np.array(init_train_objs)

    psmodel = ParetoSetModel(total_blocks, 2)
    psmodel.to(device)
    total_time = 0
    for gen_id in range(args.generations):
        t1 = time.time()
        print(f"Generation {gen_id + 1}/{args.generations}")
        # optimizer
        if gen_id > 0:
            optimizer = torch.optim.Adam(psmodel.parameters(), lr=1e-4, weight_decay=1e-4)
            n_steps = 200
        else:
            optimizer = torch.optim.Adam(psmodel.parameters(), lr=1e-3, weight_decay=1e-4)
        surrogate_model = GaussianProcess(total_blocks, 2, nu=5)
        normalized_array = (init_train_objs - init_train_objs.min(axis=0)) / (init_train_objs.max(axis=0) - init_train_objs.min(axis=0))
        obj_max = init_train_objs.max(axis=0)
        obj_min = init_train_objs.min(axis=0)
        surrogate_model.fit(init_train_seq, normalized_array.reshape(-1, 2))
        # surrogate_model.fit(init_train_seq, init_train_objs.reshape(-1, 2))
        #  Setting ideal point for [fitness, compression ratio]
        z = torch.min(torch.cat((z.reshape(1, 2), torch.from_numpy(normalized_array).to(device) - 0.1)),
                      axis=0).values.data
        nds = NonDominatedSorting()
        idx_nds = nds.do(init_train_objs)
        X_nds = init_train_seq[idx_nds[0]]
        Y_nds = init_train_objs[idx_nds[0]]
        for _ in tqdm(range(n_steps), desc="Processing steps"):
            psmodel.train()
            alpha = np.ones(2)
            pref = np.random.dirichlet(alpha, n_pref_update) #+ 0.2
            pref_vec = torch.tensor(pref).to(device).float() + 0.0001
            x, sequence = psmodel(pref_vec)
            x_np = x.detach().cpu().numpy()
            # for x_idx, x_ind in enumerate(x_np):
            #     # ktime = (total_blocks * pref_vec.cpu().numpy()[x_idx, 0]) / np.sum(x_ind)
            #     # x_ind_ = np.minimum(1, x_ind * ktime)
            #     x_np[x_idx] = process_inarr(x_ind)
            # obtain the value/grad of mean/std for each obj
            mean = torch.from_numpy(surrogate_model.evaluate(x_np)['F']).to(device)
            mean_grad = torch.from_numpy(surrogate_model.evaluate(x_np, calc_gradient=True)['dF']).to(device)

            std = torch.from_numpy(surrogate_model.evaluate(x_np, std=True)['S']).to(device)
            std_grad = torch.from_numpy(surrogate_model.evaluate(x_np, std=True, calc_gradient=True)['dS']).to(device)

            # calculate the value/grad of tch decomposition with LCB
            value = mean - coef_lcb * std
            value_grad = mean_grad - coef_lcb * std_grad
            tch_value = torch.max((1 / pref_vec) * (value - z), axis=1).values.reshape(-1, 1)
            tch_idx = torch.argmax((1 / pref_vec) * (value - z), axis=1)
            tch_idx_mat = [torch.arange(len(tch_idx)), tch_idx]
            tch_grad = (1 / pref_vec)[tch_idx_mat].view(n_pref_update, 1) * value_grad[tch_idx_mat] #+ 0.01 * torch.sum(value_grad, axis=1)
            # log_prob = -(torch.log(x+ 1e-8) * sequence + torch.log(1 - x+ 1e-8) * (1 - sequence))
            log_prob = sequence #(1-x)*sequence + (x)*(1-sequence)
            # policy_tch_grad = tch_grad * torch.sum(log_prob, axis=1).reshape(-1,1) + tch_value * prob_grad
            policy_tch_grad = tch_grad #* log_prob
            tch_grad = policy_tch_grad / torch.norm(policy_tch_grad, dim=1)[:, None]
            # gradient-based pareto set model update
            optimizer.zero_grad()
            x.backward(tch_grad)
            optimizer.step()

        # for parent in population:
        #     print(f"Parent: attn: {[int(ele) for ele in parent['attn']]} mlp: {[int(ele) for ele in parent['mlp']]}")
        psmodel.eval()

        x_values = np.linspace(0, 1, 5)
        y_values = 1 - x_values
        pref = np.array([[0.5, 0.5], [0.6, 0.4], [0.7, 0.3]])
        pref = torch.tensor(pref).to(device).float() + 0.0001
        x, X_candidate = psmodel(pref, True)
        X_candidate_numpy = x.to(torch.float64).cpu().detach().numpy()
        for x_idx, x_ind in enumerate(X_candidate_numpy):
            ktime = round(total_blocks * pref.cpu().numpy()[x_idx, 0]) / np.sum(x_ind)
            x_ind_ = np.minimum(1, ktime * x_ind)
            X_candidate_numpy[x_idx] = process_inarr(x_ind_)
        _, indices = np.unique(X_candidate_numpy, axis=0, return_index=True)
        X_candidate_numpy = X_candidate_numpy[np.sort(indices)]
        print(X_candidate_numpy)
        t2 = time.time()
        total_time += t2 - t1
        if gen_id % args.eval_every == 0 and not args.no_eval: #flattened_values = [ii + 2 if ii_idx % 3 == 0 else ii + 8 for ii_idx, ii in enumerate(ind)]
            compress_ratio_list = []
            for candidate in X_candidate_numpy:

                compress_ratio_list.append(1 - (Compress_term+ sum(candidate)) / Compress_max)
            train_ppl_list, evaluate_ppl_list = [], []
            total_eval_ppl = 0
            for candidate_idx, candidate in enumerate(X_candidate_numpy):

                load_layers(model, layer_names, candidate, args.sparse_weights_path)
                for eval_dataset_name, eval_dataset in zip(args.eval_datasets, eval_datasets):
                    ppl_eval = compute_perplexity(model, eval_dataset)
                    total_eval_ppl += ppl_eval
                    print(f"{eval_dataset_name}:candidate-{candidate_idx} {ppl_eval:.2f}")
                    log_dict[f"ppl_eval/{eval_dataset_name}_{candidate_idx}"] = ppl_eval
                evaluate_ppl_list.append(total_eval_ppl/len(eval_datasets))

                full_train_ppl = compute_perplexity(model, calibration_data)
                print(f"full train ppl:candidate-{candidate_idx} {full_train_ppl:.2e}")
                log_dict[f"full_train_ppl_{candidate_idx}"] = full_train_ppl
                compression_ratio_of = (Compress_term+ sum(candidate)) / Compress_max
                print(f"full train compression ratio:candidate-{candidate_idx} {0.05 + 0.9 * compression_ratio_of:.2e}")
                log_dict[f"full_train_compression_ratio_{candidate_idx}"] = compression_ratio_of
                train_ppl_list.append(full_train_ppl)
            hv = HV(ref_point=refer_point, axis=0)
            log_dict["HV"] =hv(np.array([evaluate_ppl_list, compress_ratio_list]).T)

            if best_hv < log_dict["HV"]:
                best_hv = log_dict["HV"]
                best_model = copy.deepcopy(psmodel)
            print(f'HV: {log_dict["HV"]}')
            print(f'Current best HV: {best_hv}')
            # if args.log_wandb:
            #     wandb.log(log_dict)
        # Generate offspring
        t3 = time.time()
        n_candidate = 2 * args.offspring
        x_values = np.linspace(0, 1, n_candidate)
        y_values = 1 - x_values
        pref = np.column_stack((x_values, y_values))

        pref = torch.tensor(pref).to(device).float() + 0.0001
        X_prob, X_candidate = psmodel(pref, True)
        X_candidate_np = X_prob.detach().cpu().numpy()
        for x_idx, x_ind in enumerate(X_candidate_np):
            ktime = (total_blocks * pref.cpu().numpy()[x_idx, 0]) / np.sum(x_ind)
            x_ind_ = np.minimum(1, x_ind * ktime)
            # X_candidate_np[x_idx] = process_inarr(x_ind_)
        Y_candidate_mean = surrogate_model.evaluate(X_candidate_np)['F']

        Y_candidata_std = surrogate_model.evaluate(X_candidate_np, std=True)['S']
        Y_candidate = Y_candidate_mean - coef_lcb * Y_candidata_std
        Y_candidate = (obj_max - obj_min) * Y_candidate + obj_min
        # greedy batch selection
        best_subset_list = []
        Y_p = Y_nds
        for b in range(n_sample):
            hv = HV(ref_point=np.max(np.vstack([Y_p, Y_candidate]), axis=0))
            best_hv_value = 0
            best_subset = None
            for k in range(len(Y_candidate)):
                Y_subset = Y_candidate[k]
                Y_comb = np.vstack([Y_p, Y_subset])
                hv_value_subset = hv(Y_comb)
                if hv_value_subset > best_hv_value:
                    best_hv_value = hv_value_subset
                    best_subset = [k]
            Y_p = np.vstack([Y_p, Y_candidate[best_subset]])
            best_subset_list.append(best_subset)
        best_subset_list = np.array(best_subset_list).T[0]
        # X_candidate = torch.tensor(X_candidate_np).to(device)
        X_new = X_candidate_np[best_subset_list]
        generated_population_candidates = (
            []
        )
        compress_ratio_list2 = []
        for x_new in X_new:
            compress_ratio_list2.append(1 - (Compress_term+ sum(x_new)) / Compress_max)
            generated_population_candidates.append(x_new)

        fitness_2 = evaluate_fitness(
            model=model,
            layer_names=layer_names,
            sparse_weights_path=args.sparse_weights_path,
            candidates=generated_population_candidates,
            calibration_data=calibration_data,
            num_tokens=args.initial_tokens,
            fitness_fn=args.fitness_fn,
            target_logits=target_logits)

        Y_new = np.array([[i, j] for i, j in zip(fitness_2, compress_ratio_list2)])
        # update the set of evaluated solutions (X,Y)
        init_train_seq = np.vstack([init_train_seq, X_new])
        init_train_objs = np.vstack([init_train_objs, Y_new])
        ####################################################################################################
        population = ([])
        for ind in init_train_seq:
            population.append(ind)
        t4 = time.time()
        total_time += t4 - t3
    print("Final configuration:")
    print(f'Total training time:{total_time}')
    # Final evaluation

    pref = np.array([[0.5, 0.5], [0.55, 0.45], [0.6, 0.4], [0.65, 0.35], [0.7, 0.3],
                     [0.75, 0.25], [0.8, 0.2], [0.85, 0.15], [0.9, 0.1]])
    pref = torch.tensor(pref).to(device).float() + 0.0001

    x_prob, X_candidate = best_model(pref, True)
    X_candidate_numpy = x_prob.to(torch.float64).cpu().detach().numpy()
    for x_idx, x_ind in enumerate(X_candidate_numpy):
        ktime = (total_blocks * pref.cpu().numpy()[x_idx, 0]) / np.sum(x_ind)
        x_ind_ = np.minimum(1, x_ind * ktime)
        X_candidate_numpy[x_idx] = process_inarr(x_ind_)
    train_ppl_list, evaluate_ppl_list = [], []
    for candidate_idx, candidate in enumerate(X_candidate_numpy):
        load_layers(model, layer_names, candidate, args.sparse_weights_path)
        # log_dict["train_fitness"] = train_fitnesses[0]
        # Evaluate current search point
        total_eval_ppl = 0
        for eval_dataset_name, eval_dataset in zip(args.eval_datasets, eval_datasets):
            ppl_eval = compute_perplexity(model, eval_dataset)
            total_eval_ppl += ppl_eval
            print(f"{eval_dataset_name}:candidate-{candidate_idx} {ppl_eval:.2f}")
            log_dict[f"ppl_eval/{eval_dataset_name}_{candidate_idx}"] = ppl_eval
        evaluate_ppl_list.append(total_eval_ppl / len(eval_datasets))

        full_train_ppl = compute_perplexity(model, calibration_data)
        print(f"full train ppl:candidate-{candidate_idx} {full_train_ppl:.2e}")
        log_dict[f"full_train_ppl_{candidate_idx}"] = full_train_ppl
        compression_ratio_of = (Compress_term+ sum(candidate)) / Compress_max
        print(f"full train compression ratio:candidate-{candidate_idx} {0.05 + 0.9 * compression_ratio_of:.2e}")
        log_dict[f"full_train_compression_ratio_{candidate_idx}"] = compression_ratio_of
        train_ppl_list.append(full_train_ppl)
    if args.drop_config_dir:
        os.makedirs(args.drop_config_dir, exist_ok=True)
        for p in range(len(X_candidate_numpy)):
            with open(os.path.join(args.drop_config_dir, f"{args.model_name_or_path.split('/')[1]}" + f'cond_layer_prune_config_lcb0.1_{p}.txt'), "w") as f:
                f.write("\n".join([f"{layer_name}: {level}" for layer_name, level in zip(layer_names, X_candidate_numpy[p])]))
    # if args.log_wandb:
    #     wandb.log(log_dict)


if __name__ == "__main__":
    main()
