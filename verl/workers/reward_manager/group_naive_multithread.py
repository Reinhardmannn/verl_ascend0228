# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import defaultdict
from typing import Any
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

import torch

from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager

from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import json
step = 0
@register("group_naive_multithread")
class GroupNaiveMultithreadRewardManager(AbstractRewardManager):
    """The reward manager."""

    def __init__(
        self, tokenizer, num_examine, compute_score=None, reward_fn_key="data_source", max_workers: int = 64, max_resp_len = None, overlong_buffer_cfg=None, reward_timeout: int = 1500
    ) -> None:
        """
        Initialize the NaiveRewardManager instance.

        Args:
            tokenizer: The tokenizer used to decode token IDs into text.
            num_examine: The number of batches of decoded responses to print to the console for debugging purpose.
            compute_score: A function to compute the reward score. If None, `default_compute_score` will be used.
            reward_fn_key: The key used to access the data source in the non-tensor batch data. Defaults to
                "data_source".
            max_workers: The maximum number of threads to use for parallel score computation.
        """
        self.tokenizer = tokenizer  # Store the tokenizer for decoding token IDs
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key  # Store the key for accessing the data source
        self.max_workers = max_workers

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        """We will expand this function gradually based on the available datasets"""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if "rm_scores" in data.batch.keys():
            if return_dict:
                reward_extra_keys = data.meta_info.get("reward_extra_keys", [])
                reward_extra_info = {key: data.non_tensor_batch[key] for key in reward_extra_keys}
                return {"reward_tensor": data.batch["rm_scores"], "reward_extra_info": reward_extra_info}
            else:
                return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        # Group by logid
        grouped_tasks = defaultdict(list)
        for i in range(len(data)):
            data_item = data[i]
            logid = data_item.non_tensor_batch.get("extra_info", {}).get("logid", i)
            grouped_tasks[logid].append(i)

        tasks = []
        data_info_for_post_processing = []

        for logid, indices in grouped_tasks.items():
            first_item_index = indices[0]
            data_item = data[first_item_index]

            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]
            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)

            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source = data_item.non_tensor_batch[self.reward_fn_key]
            extra_info = data_item.non_tensor_batch.get("extra_info", {})
            num_turns = data_item.non_tensor_batch.get("__num_turns__", None)
            extra_info["num_turns"] = num_turns

            response_str_list = []
            valid_response_length_list = []
            original_indices = []

            for i in indices:
                data_item = data[i]
                response_ids = data_item.batch["responses"]
                valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
                valid_response_ids = response_ids[:valid_response_length]
                response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)

                response_str_list.append(response_str)
                valid_response_length_list.append(valid_response_length)
                original_indices.append(i)

            tasks.append(
                {
                    "data_source": data_source,
                    "solution_str_list": response_str_list,
                    "ground_truth": ground_truth,
                    "extra_info": extra_info,
                }
            )
            data_info_for_post_processing.append(
                {
                    "valid_response_length_list": valid_response_length_list,
                    "prompt_str": prompt_str,
                    "response_str_list": response_str_list,
                    "ground_truth": ground_truth,
                    "data_source": data_source,
                    "original_indices": original_indices,
                }
            )
        # global step
        # step += 1
        # with open(f'/mnt/bn/zhuzhanbiao1/open_verl/group_naive_multithread-{step}.jsonl', 'w') as f:
        #     for task in tasks:
        #         json.dump(task, f, ensure_ascii=False)
        #         f.write('\n')
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = [executor.submit(self.compute_score, **p) for p in tasks]
            scores_list = []
            for future in tqdm(as_completed(futures), total=len(futures), desc="Computing scores"):
                scores_list.append(future.result())

        already_print_data_sources = {}
        for i, scores in enumerate(scores_list):
            info = data_info_for_post_processing[i]
            original_indices = info["original_indices"]
            valid_response_length_list = info["valid_response_length_list"]

            for j, score in enumerate(scores):
                original_index = original_indices[j]
                valid_response_length = valid_response_length_list[j]

                if isinstance(score, dict):
                    reward = score["score"]
                    # Store the information including original reward
                    for key, value in score.items():
                        reward_extra_info[key].append(value)
                else:
                    reward = score

                reward_tensor[original_index, valid_response_length - 1] = reward

            data_source = info["data_source"]
            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print("[prompt]", info["prompt_str"])
                print("[response_list]", info["response_str_list"])
                print("[ground_truth]", info["ground_truth"])
                if isinstance(scores[0], dict):
                    for j, score in enumerate(scores):
                        print(f"--- Response {j+1} ---")
                        for key, value in score.items():
                            print(f"[{key}]", value)
                else:
                    print("[scores]", scores)

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor