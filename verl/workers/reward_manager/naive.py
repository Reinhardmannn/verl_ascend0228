from collections import defaultdict, Counter
import torch
from verl import DataProto
from verl.utils.reward_score import _default_compute_score
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import time
from verl.workers.reward_manager import register

max_workers = 100

@register("naive")
class NaiveRewardManager:
    """The reward manager with grouped prompt processing."""

    def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key="data_source") -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = compute_score or _default_compute_score
        self.reward_fn_key = reward_fn_key
        self.step = 0

    def process_prompt_group(self, prompt_str, items):
        """Process a single prompt group and return the results."""
        response_strs = []
        ground_truths = []
        extra_infos = []
        data_sources = []
        valid_response_lengths = []
        indices = []
        
        # Gather all data for this prompt group
        for idx, data_item in items:
            indices.append(idx)
            
            # Extract response
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]
            valid_response_lengths.append(valid_response_length)
            
            # Decode response
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            response_strs.append(response_str)
            
            # Gather additional data
            ground_truths.append(data_item.non_tensor_batch["reward_model"]["ground_truth"])
            data_source = data_item.non_tensor_batch[self.reward_fn_key]
            data_sources.append(data_source)
            extra_infos.append(data_item.non_tensor_batch.get("extra_info", None))
        
        # Call compute_score on the entire group
        start_time_acc_reward = time.time()
        scores = self.compute_score(
            data_source=data_sources[0],
            solution_strs=response_strs,
            ground_truths=ground_truths,
            total_step=self.step,
            extra_info=extra_infos[0]
        )

        return {
            'prompt_str': prompt_str,
            'indices': indices,
            'scores': scores,
            'valid_response_lengths': valid_response_lengths,
            'data_sources': data_sources
        }

    def __call__(self, data: DataProto, return_dict=False):
        """Process prompts in groups and compute rewards."""

        self.step += 1

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        """
        如果存在奖励模型（Reward Model，简称 rm）计算出的分数，我们就直接返回这些分数。否则，我们就通过奖励模型计算函数（rm_score_fn）来计算分数。
        所以就算有了 RM，还是会调用这个脚本，不过到这里也就停了
        """
        if "rm_scores" in data.batch.keys():
            if return_dict:
                return {"reward_tensor": data.batch["rm_scores"]}
            else:
                return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)
        already_print_data_sources = {}
        
        # Decode all prompts and group by identical prompts
        prompt_groups = defaultdict(list)
        
        # First pass: decode prompts and organize items by prompt
        for i in range(len(data)):
            data_item = data[i]
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]
            
            # Decode prompt to string
            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            
            # Group data items by identical prompts
            prompt_groups[prompt_str].append((i, data_item))
        
        # Check that all prompt groups have the same size
        first_group_size = len(next(iter(prompt_groups.values())))
        for prompt_str, items in prompt_groups.items():
            assert len(items) == first_group_size, f"Prompt '{prompt_str[:100]}' has {len(items)} items, expected {first_group_size}"
        
        # Initialize accumulators for overall statistics printing
        overall_scores_for_stats_dict = defaultdict(list)
        overall_scores_for_stats_numeric = []
        # None: undetermined, True: scores are dicts, False: scores are numeric
        determined_score_type_overall = None

        # 使用线程池进行并行处理，并发度为max_workers
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            # Submit all prompt groups for parallel processing
            future_to_prompt = {
                executor.submit(self.process_prompt_group, prompt_str, items): prompt_str 
                for prompt_str, items in prompt_groups.items()
            }
            
            # Process results as they complete
            for future in as_completed(future_to_prompt):
                try:
                    result = future.result()
                    prompt_str = result['prompt_str']
                    indices = result['indices']
                    scores = result['scores']
                    valid_response_lengths = result['valid_response_lengths']
                    data_sources = result['data_sources']
                    
                    # Accumulate scores for overall statistics
                    if scores: # Ensure scores list is not empty for the current group
                        if determined_score_type_overall is None: # Determine type from the first non-empty scores list encountered
                            if isinstance(scores[0], dict):
                                determined_score_type_overall = True
                            elif isinstance(scores[0], (int, float)):
                                determined_score_type_overall = False
                        
                        if determined_score_type_overall is True:
                            for score_item_from_group in scores: # score_item_from_group is a dict
                                if isinstance(score_item_from_group, dict):
                                    for key, value in score_item_from_group.items():
                                        if isinstance(value, (int, float)): # Collect only numeric values
                                            overall_scores_for_stats_dict[key].append(value)
                        elif determined_score_type_overall is False:
                            for score_item_from_group in scores: # score_item_from_group is a number
                                if isinstance(score_item_from_group, (int, float)):
                                    overall_scores_for_stats_numeric.append(score_item_from_group)

                    # Process the scores and update reward_tensor
                    # 'score' here refers to an individual item from the 'scores' list for the current group.
                    for i, (idx, score, valid_response_length) in enumerate(zip(indices, scores, valid_response_lengths)):
                        if isinstance(score, dict):
                            reward = score["score"]
                            # Store the information including original reward
                            for key, value in score.items():
                                reward_extra_info[key].append(value)
                        else:
                            reward = score
                        reward_tensor[idx, valid_response_length - 1] = reward

                        # Print examples if needed
                        data_source = data_sources[i]
                        if data_source not in already_print_data_sources:
                            already_print_data_sources[data_source] = 0
                        
                        if already_print_data_sources[data_source] < self.num_examine:
                            already_print_data_sources[data_source] += 1
                            
                except Exception as e:
                    while True:
                        print("-"*100)
                        print(f"Error processing prompt group: {e}")
                        print("-"*100)
        
        # After processing all prompt groups, print overall statistics
        if determined_score_type_overall is True and overall_scores_for_stats_dict:
            print(f"\n--- Overall Statistics for All Prompt Groups (scores were dictionaries) ---")
            print("step: ", self.step, end="; ")
            print("group size: ", first_group_size, end="; ")
            print("data nums", len(data))
            for key, num_list in overall_scores_for_stats_dict.items():
                if num_list: # Ensure list is not empty for the key
                    values_tensor = torch.tensor(num_list, dtype=torch.float32)
                    if values_tensor.numel() > 0: # Ensure tensor is not empty
                        quantiles_to_compute = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], device=values_tensor.device)
                        stats = torch.quantile(values_tensor, quantiles_to_compute)
                        print(f"  Stats for '{key}': Min={stats[0].item():.2f}, 25%={stats[1].item():.2f}, 50%={stats[2].item():.2f}, 75%={stats[3].item():.2f}, Max={stats[4].item():.2f}")
        elif determined_score_type_overall is False and overall_scores_for_stats_numeric:
            print(f"\n--- Overall Statistics for All Prompt Groups (scores were numeric) ---")
            print("step: ", self.step, end="; ")
            print("group size: ", first_group_size, end="; ")
            print("data nums", len(data))
            if overall_scores_for_stats_numeric: # Ensure list is not empty
                values_tensor = torch.tensor(overall_scores_for_stats_numeric, dtype=torch.float32)
                if values_tensor.numel() > 0: # Ensure tensor is not empty
                    quantiles_to_compute = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], device=values_tensor.device)
                    stats = torch.quantile(values_tensor, quantiles_to_compute)
                    print(f"  Stats for all scores: Min={stats[0].item():.2f}, 25%={stats[1].item():.2f}, 50%={stats[2].item():.2f}, 75%={stats[3].item():.2f}, Max={stats[4].item():.2f}")
        
        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor