import argparse
import random
import os
import copy
import time

import numpy as np
from sympy.physics.units import stefan
from tqdm import trange
from typing import List, Optional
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


def get_layer_drop_config(removed_state) -> List[str]:
    num_blocks = len(removed_state["attn"])
    drop_config = ["none"] * num_blocks
    for i in range(num_blocks):
        if removed_state["attn"][i] and removed_state["mlp"][i]:
            drop_config[i] = "attn+mlp"
        elif removed_state["attn"][i]:
            drop_config[i] = "attn"
        elif removed_state["mlp"][i]:
            drop_config[i] = "mlp"
    return drop_config


def compute_pbi(F_x, O_j, lam, theta):
    O_j = O_j.unsqueeze(2)
    w_norm = torch.norm(lam, dim=1, keepdim=True)  # shape: (batch_size, 1)
    delta = F_x  # shape: (batch_size, 2, n_points)
    lam_norm = (lam / w_norm).unsqueeze(2)
    # sign_1 = torch.sign(lam_norm * O_j)
    d1 = torch.sum(torch.abs(lam_norm * O_j) * F_x, dim=1)

    projection = (O_j - d1.unsqueeze(1) * lam_norm) / torch.norm(O_j - d1.unsqueeze(1) * lam_norm, dim=1, keepdim=True)
    d2 = torch.sum(projection * F_x, dim=1)
    g_pbi = d1 + theta * d2  # shape: (batch_size, n_points)

    return g_pbi


def get_legal_mask(legal_to_drop_path, num_blocks):
    if legal_to_drop_path is None:
        legal_to_drop = {"attn": [True] * num_blocks, "mlp": [True] * num_blocks}
        return legal_to_drop

    with open(legal_to_drop_path, "r") as file:
        lines = file.readlines()
    lines = [line.strip() for line in lines]

    assert (
            len(lines) == num_blocks
    ), "Number of blocks in model and legal_to_drop file do not match (If two_consecutive is set, number of blocks should be half of the model)"

    legal_to_drop = {"attn": [False] * len(lines), "mlp": [False] * len(lines)}
    for i in range(len(lines)):
        if lines[i] == "attn+mlp":
            legal_to_drop["attn"][i] = True
            legal_to_drop["mlp"][i] = True
        elif lines[i] == "attn":
            legal_to_drop["attn"][i] = True
        elif lines[i] == "mlp":
            legal_to_drop["mlp"][i] = True
    return legal_to_drop


# check if only blocks are dropped that are allowed to be dropped
def is_valid_state(removed_state, legal_to_drop):
    for subblock_type in ["attn", "mlp"]:
        for i in range(len(legal_to_drop[subblock_type])):
            if not legal_to_drop[subblock_type][i] and removed_state[subblock_type][i]:
                return False
    return True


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
    parser.add_argument("--drop_config_dir", type=str, help="Where to save layer drop config.")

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
    args.calibration_sequence_length = args.calibration_sequence_length or model.config.max_position_embeddings
    calibration_data = get_data(
        args.calibration_data,
        args.calibration_tokens,
        args.calibration_sequence_length,
        tokenizer,
        train=True,
    )
    # Load evaluation data
    args.sequence_length = args.eval_sequence_length or model.config.max_position_embeddings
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

    layers = get_layers(model)
    total_blocks = len(layers)

    if args.drop_two_consecutive:
        # assert total_blocks % 2 == 0 and blocks_to_remove % 2 == 0, "Number of total and removed blocks must be even"
        total_blocks = total_blocks // 2  # view two consecutive blocks as one block

    for layer in layers:
        dummy_initialize(getattr(layer, get_attn_layer_name(model)))
        dummy_initialize(getattr(layer, get_mlp_layer_name(model)))

    legal_mask = get_legal_mask(
        args.legal_to_drop_path, total_blocks
    )  # mask of blocks that can be dropped (all blocks by default)

    initial_population_candidates = (
        []
    )
    x_init = lhs(total_blocks * 2, args.initially_generated)
    for x_idx, x in enumerate(x_init):
        removed_state = {"attn": [False] * total_blocks, "mlp": [False] * total_blocks}

        # attn_legal_ind = [i for i in range(total_blocks) if legal_mask["attn"][i]]
        # attn_remove_ind = random.sample(attn_legal_ind, blocks_to_remove)
        sparty_ratio = random.uniform(0.05, 0.85)  # 0.6 * (0.1 + x_idx/total_blocks)
        for ind in range(total_blocks):
            if x[ind] <= sparty_ratio:
                removed_state["attn"][ind] = True

        for ind in range(total_blocks):
            if x[total_blocks + ind] <= sparty_ratio:
                removed_state["mlp"][ind] = True

        if args.drop_entire_block:
            removed_state["mlp"] = copy.deepcopy(removed_state["attn"])
        if removed_state in initial_population_candidates:  # avoid duplicates
            continue
        if not is_valid_state(removed_state, legal_mask):
            continue

        initial_population_candidates.append(removed_state)

    train_fitnesses = evaluate_fitness(
        model=model,
        layers=layers,
        candidates=initial_population_candidates,
        num_survive=args.population_size,
        calibration_data=calibration_data,
        invert_fitness=args.invert_fitness,
        drop_two_consecutive=args.drop_two_consecutive,
        num_tokens=args.initial_tokens,
        fitness_fn=args.fitness_fn,
        target_logits=target_logits,
    )
    log_dict = {}
    # Define Pareto set model

    coef_lcb = args.coef
    n_pref_update = args.pref_bs
    n_steps = args.n_steps
    refer_point = [500, 1]
    n_sample = args.offspring
    max_hv = Max_HyperVolume(object_number=2)
    z = torch.zeros(2).to(device)
    best_hv = 0
    # collected init data for training Gaussian process
    init_train_seq = []
    init_train_objs = []
    for idx, ind in enumerate(initial_population_candidates):
        flattened_values = [int(value) for sublist in ind.values() for value in sublist]
        init_train_seq.append(flattened_values)
        _fitness = np.log(1 + train_fitnesses[idx])
        _compress_ratio = 1 - sum(flattened_values) / len(flattened_values)
        init_train_objs.append([_fitness, _compress_ratio])
    print(init_train_objs)
    init_train_seq = np.array(init_train_seq)
    init_train_objs = np.array(init_train_objs)
    psmodel = ParetoSetModel(total_blocks * 2, 2)
    psmodel.to(device)
    total_time = 0
    for gen_id in range(args.generations):
        print(f"Generation {gen_id + 1}/{args.generations}")
        # optimizer
        if gen_id > 0:
            optimizer = torch.optim.Adam(psmodel.parameters(), lr=1e-4, weight_decay=1e-4)
            n_steps = 200
        else:
            optimizer = torch.optim.Adam(psmodel.parameters(), lr=1e-3, weight_decay=1e-4)
        t1 = time.time()
        surrogate_model = GaussianProcess(total_blocks * 2, 2, nu=5)

        surrogate_model.fit(init_train_seq, init_train_objs.reshape(-1, 2))
        #  Setting ideal point for [fitness, compression ratio]
        z = torch.min(torch.cat((z.reshape(1, 2), torch.from_numpy(init_train_objs).to(device) - 0.1)),
                      axis=0).values.data
        nds = NonDominatedSorting()
        idx_nds = nds.do(init_train_objs)
        X_nds = init_train_seq[idx_nds[0]]
        Y_nds = init_train_objs[idx_nds[0]]
        for _ in tqdm(range(n_steps), desc="Processing steps"):
            psmodel.train()
            alpha = np.ones(2)
            pref = np.random.dirichlet(alpha, n_pref_update)  # + 0.2
            pref_vec = torch.tensor(pref).to(device).float() + 0.0001
            x, sequence = psmodel(pref_vec)
            x_np = sequence.detach().cpu().numpy()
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
            # tch_grad = (1 / pref_vec)[tch_idx_mat].view(n_pref_update, 1) * value_grad[
            #     tch_idx_mat]  # + 0.01 * torch.sum(value_grad, axis=1)
            tch_grad = compute_pbi(value_grad, value, pref_vec, 5)

            # policy_tch_grad = tch_grad * torch.sum(log_prob, axis=1).reshape(-1,1) + tch_value * prob_grad
            policy_tch_grad = tch_grad  # * log_prob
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
        pref = np.array([[0, 1], [0.125, 0.875], [0.25, 0.75], [0.375, 0.625], [0.5, 0.5], [0.625, 0.375]])

        pref = torch.tensor(pref).to(device).float() + 0.0001
        _, X_candidate = psmodel(pref, True)
        X_candidate_numpy = X_candidate.to(torch.float64).cpu().detach().numpy()
        _, indices = np.unique(X_candidate_numpy, axis=0, return_index=True)
        X_candidate_numpy = X_candidate_numpy[np.sort(indices)]
        t2 = time.time()
        total_time += t2 - t1
        print(X_candidate_numpy)
        if gen_id % args.eval_every == 0 and not args.no_eval:
            compress_ratio_list = [np.sum(candidate) / (2 * total_blocks) for candidate in X_candidate_numpy]
            train_ppl_list, evaluate_ppl_list = [], []
            total_eval_ppl = 0
            for candidate_idx, candidate in enumerate(X_candidate_numpy):
                restored_dict = {
                    "attn": [bool(candidate[i]) for i in range(total_blocks)],
                    "mlp": [bool(candidate[i + total_blocks]) for i in range(total_blocks)]
                }

                load_states(model, layers, restored_dict, args.drop_two_consecutive)

                for eval_dataset_name, eval_dataset in zip(args.eval_datasets, eval_datasets):
                    ppl_eval = compute_perplexity(model, eval_dataset)
                    total_eval_ppl += ppl_eval
                    print(f"{eval_dataset_name}:candidate-{candidate_idx} {ppl_eval:.2f}")
                    log_dict[f"ppl_eval/{eval_dataset_name}_{candidate_idx}"] = ppl_eval
                evaluate_ppl_list.append(total_eval_ppl / len(eval_datasets))

                full_train_ppl = compute_perplexity(model, calibration_data)
                print(f"full train ppl:candidate-{candidate_idx} {full_train_ppl:.2e}")
                log_dict[f"full_train_ppl_{candidate_idx}"] = full_train_ppl
                compression_ratio_of = np.sum(candidate) / (total_blocks * 2)
                print(f"full train compression ratio:candidate-{candidate_idx} {compression_ratio_of:.2e}")
                log_dict[f"full_train_compression_ratio_{candidate_idx}"] = compression_ratio_of
                train_ppl_list.append(full_train_ppl)
            hv = HV(ref_point=refer_point, axis=0)
            log_dict["HV"] = hv(np.array([evaluate_ppl_list, compress_ratio_list]).T)

            if best_hv < log_dict["HV"]:
                best_hv = log_dict["HV"]
                best_model = copy.deepcopy(psmodel)
            print(f'HV: {log_dict["HV"]}')
            print(f'Current best HV: {best_hv}')
            # if args.log_wandb:
            #     wandb.log(log_dict)
        # Generate offspring
        t1 = time.time()
        n_candidate = 224 * args.offspring
        x_values = np.linspace(0, 1, n_candidate)
        y_values = 1 - x_values
        pref = np.column_stack((x_values, y_values))

        pref = torch.tensor(pref).to(device).float() + 0.0001
        X_prob, X_candidate = psmodel(pref, True)
        X_candidate_np = X_candidate.detach().cpu().numpy()
        Y_candidate_mean = surrogate_model.evaluate(X_candidate_np)['F']

        Y_candidata_std = surrogate_model.evaluate(X_candidate_np, std=True)['S']
        Y_candidate = Y_candidate_mean - coef_lcb * Y_candidata_std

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
            compress_ratio_list2.append(1 - sum(x_new) / len(x_new))
            restored_dict = {
                "attn": [bool(x_new[i]) for i in range(total_blocks)],
                "mlp": [bool(x_new[i + total_blocks]) for i in range(total_blocks)]
            }
            generated_population_candidates.append(restored_dict)

        fitness_2 = evaluate_fitness(
            model=model,
            layers=layers,
            candidates=generated_population_candidates,
            num_survive=args.population_size,
            calibration_data=calibration_data,
            invert_fitness=args.invert_fitness,
            drop_two_consecutive=args.drop_two_consecutive,
            num_tokens=args.initial_tokens,
            fitness_fn=args.fitness_fn,
            target_logits=target_logits,
        )
        Y_new = np.array([[np.log(1 + i), j] for i, j in zip(fitness_2, compress_ratio_list2)])
        # update the set of evaluated solutions (X,Y)
        init_train_seq = np.vstack([init_train_seq, X_new])
        init_train_objs = np.vstack([init_train_objs, Y_new])
        t2 = time.time()
        total_time += t2 - t1
        ####################################################################################################

        population = ([])
        for ind in init_train_seq:
            restored_dict = {
                "attn": [bool(ind[i]) for i in range(total_blocks)],
                "mlp": [bool(ind[i + total_blocks]) for i in range(total_blocks)]
            }
            population.append(restored_dict)

        if args.drop_config_dir:
            os.makedirs(args.drop_config_dir, exist_ok=True)
            with open(os.path.join(args.drop_config_dir,
                                   f"{args.model_name_or_path.split('/')[1]}" + 'cond_layer_drop_config.txt'),
                      "w") as f:
                for p in range(len(population)):
                    layer_drop_config = get_layer_drop_config(population[p])
                    for line in layer_drop_config:
                        f.write(line + "\n")
                    f.write("---------------------" + "\n")

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        # Save model
        torch.save(model, os.path.join(args.save_dir, "final_model.pth"))
        # Save layer drop config
        with open(os.path.join(args.save_dir, "layer_drop_config_ws.txt"), "w") as f:
            for line in layer_drop_config:
                f.write(line + "\n")

    print("Final configuration:")
    # for line in layer_drop_config:
    #     print(line)
    print(f'total time:{total_time}')
    # Final evaluation

    pref = np.array([[0.125, 0.875], [0.25, 0.75], [0.375, 0.625], [0.5, 0.5], [0.625, 0.375], [0.75, 0.25]])

    pref = torch.tensor(pref).to(device).float() + 0.0001

    _, X_candidate = best_model(pref, True)
    X_candidate_numpy = X_candidate.to(torch.float64).cpu().detach().numpy()
    train_ppl_list, evaluate_ppl_list = [], []
    for candidate_idx, candidate in enumerate(X_candidate_numpy):
        restored_dict = {
            "attn": [bool(candidate[i]) for i in range(total_blocks)],
            "mlp": [bool(candidate[i + total_blocks]) for i in range(total_blocks)]
        }
        load_states(model, layers, restored_dict, args.drop_two_consecutive)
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
        compression_ratio_of = np.sum(candidate) / (total_blocks * 2)
        print(f"full train compression ratio:candidate-{candidate_idx} {compression_ratio_of:.2e}")
        log_dict[f"full_train_compression_ratio_{candidate_idx}"] = compression_ratio_of
        train_ppl_list.append(full_train_ppl)

    # if args.log_wandb:
    #     wandb.log(log_dict)


if __name__ == "__main__":
    main()
