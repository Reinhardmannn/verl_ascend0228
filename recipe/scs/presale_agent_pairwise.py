import io
import logging
import os
import random
import re
import time
import requests
from openai import OpenAI
from PIL import Image
from jinja2 import Template
import verl.utils.torch_functional as verl_F
from verl.utils.dataset.rl_dataset import RLHFDataset
from verl.utils.model import compute_position_id_with_mask
from concurrent.futures import ThreadPoolExecutor, as_completed
from recipe.scs.split import filter_kefu, split_conversation
from recipe.scs.emoji_utils import extract_emojis
from recipe.scs.vec_sim import compute_similarity_batch
from recipe.scs.risk_utils import is_fake_advertising
from recipe.scs.rank_utils import parse_merge_result
from pprint import pprint
import torch
from collections import defaultdict

logger = logging.getLogger(__name__)

from ast import Not
import json
import requests

psm2Client = {}
MAX_TRY_CNT = 5



def mixinfer_inference(psm, system_prompt: str, prompt: str, temperature: float = 0.1, max_tokens = 2048, stop = [], enable_thinking = False, type = 'ark'):
    cnt = 0
    if type not in ['psm-raw', 'psm-openai', 'arnold-openai', 'openai', 'ark']:
        raise NotImplementedError
    while cnt < MAX_TRY_CNT:
        try:
            if type == 'psm-raw':
                return mixinfer_raw_inference(psm, system_prompt, prompt, temperature, max_tokens, stop, enable_thinking)
            elif type == 'psm-openai':
                return mixinfer_openai_inference(psm, system_prompt, prompt, temperature, max_tokens, stop, enable_thinking)
            elif type == 'arnold-openai':
                return mixinfer_openai_arnold_inference(psm, system_prompt, prompt, temperature, max_tokens, stop, enable_thinking)
            elif type == 'openai':
                return mixinfer_openai_gateway_inference(psm, system_prompt, prompt, temperature, max_tokens, stop, enable_thinking)
            elif type == 'ark':
                return ark_gateway_inference(psm, system_prompt, prompt, temperature, max_tokens, stop, enable_thinking)
            else:
                raise NotImplementedError
        except Exception as e:
            cnt += 1
            if cnt == MAX_TRY_CNT:
                print(f"mixinfer inference failed after {MAX_TRY_CNT} times")
                return ""
            logger.info(f"mixinfer inference failed, try {cnt} times, error: {e}")
            print(f"mixinfer inference failed, try {cnt} times, error: {e}")
            time.sleep(1)
            continue
    return ""


mfip_server_addr = "https://mixinfer.bytedance.net/controller"
model_name = "Qwen3-32B"

batch_size = 128


from tqdm import tqdm
# API调用函数
def api_generate(instance_address, request):
    response = requests.post(
        f"{instance_address}/api_generate",
        json=request,
        timeout=15
    )
    response.raise_for_status()
    res = json.loads(response.content.decode())
    return res["out_texts"][0].split("</think>")[-1]



# 带锁的地址获取函数
def get_cluster_address(model_name):
    request = {"server_cluster_name": model_name}
    response = requests.post(
        f"{mfip_server_addr}/list_clusters_all_info",
        json=request
    )
    data = json.loads(response.content.decode())
    return list(data["content"][model_name].keys())


# addresses = get_cluster_address(model_name)

def mixinfer_arnold_openai_inference(model_name, system_prompt: str, prompt: str, temperature: float = 0.1, max_tokens = 2048, stop = [], enable_thinking = True):
    request = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt + " /no_think"}
            ],
        "params": {"mfip_max_new_tokens": 2048}
    }
    instance_address = random.choice(addresses)
    resp = api_generate(instance_address, request)
    resp = resp.split("</think>")[-1]
    return resp

def mixinfer_openai_inference(psm, system_prompt: str, prompt: str, temperature: float = 0.1, max_tokens = 2048, stop = [], enable_thinking = True):        
        if psm not in psm2Client:
            psm2Client[psm] = Client(f"sd://{psm}")
        client = psm2Client[psm]
        mixinfer_v1_request = {
            "mixinfer_v1_request": [json.dumps({
                "mixinfer_input": {
                    # "model": "Qwen/Qwen2.5-VL-7B-Instruct",
                    "messages": [
                        {
                            "role": "system",
                            "content": system_prompt,
                        },
                        {
                            "role": "user",
                            "content": prompt,
                        },
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "stop" : stop,
                    "extra_body": {
                        "chat_template_kwargs": {
                            "enable_thinking": enable_thinking
                        },  # default to True
                    },
                },
                "mixinfer_params": {
                    "api_key": "mixinfer_test",
                },
            }).encode()]
        }
        model_name = "ECOM_MFIP_SERVER"
        results = client.matx_inference(model_name, mixinfer_v1_request)
        output = results.output_bytes_lists['mixinfer_v1_response'][-1]
        mfip_output = json.loads(output.decode())
        response = mfip_output['mixinfer_output']['choices'][-1]['message']['content']
        return response

ip_list = [
    '2605:340:cd51:603:4e99:b766:53ae:7b92',
    '2605:340:cd51:601:3542:231d:ac72:3ed6',
    '2605:340:cd51:603:4e99:b766:53ae:7b92',
    '2605:340:cd51:602:60ec:d909:4f97:ed5a',
    '2605:340:cd51:601:5876:32da:83a9:f256',
    '2605:340:cd51:603:5aef:caf5:fc3:7075',
    '2605:340:cd51:603:7801:7075:8a0d:1257',
    '2605:340:cd51:602:e7d5:14ff:bc17:db12'
]
port_list = [
    '10700',
    '9263',
    '10711',
    '10290',
    '9444',
    '10997',
    '11100',
    '10034'
]
# url_list = os.listdir(path='/mnt/hdfs/zhuzhanbiao.zzb/sglang/59598793/')

# print(url_list)

def mixinfer_openai_gateway_inference(psm, system_prompt: str, prompt: str, temperature: float = 0.1, max_tokens = 2048, stop = [], enable_thinking = False):
    import openai
    
    openaiBaseUrl = "https://algo-arch-api.byted.org/ai-gateway/openai/v1"

    client = openai.OpenAI(
        base_url=openaiBaseUrl,
        api_key=f"mixinfer_test",
    )

    # 非流式用法:

    completion = client.chat.completions.create(
        model=f"aigateway://gateway/mixinfer/{psm}?dc=lf&dc=hl&dc=lq",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt },
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body={
            "chat_template_kwargs": {
                "enable_thinking": enable_thinking
            },  # default to True
        },
    )
    # print("content is:", completion.choices[0].message.content)
    return completion.choices[0].message.content

def ark_gateway_inference(psm, system_prompt: str, prompt: str, temperature: float = 0.1, max_tokens = 2048, stop = [], enable_thinking = False):
    import openai
    
    openaiBaseUrl = "https://ark-cn-beijing.bytedance.net/api/v3"

    client = openai.OpenAI(
        base_url=openaiBaseUrl,
        api_key=f"13d679b0-5118-42bf-a664-a95ae4bb2c7c",
    )

    # 非流式用法:

    completion = client.chat.completions.create(
        model=f"ep-20251021205238-vsq2j",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt },
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body={
            "chat_template_kwargs": {
                "enable_thinking": enable_thinking
            },  # default to True
        },
    )
    # print("content is:", completion.choices[0].message.content)
    return completion.choices[0].message.content

def mixinfer_openai_arnold_inference(psm, system_prompt: str, prompt: str, temperature: float = 0.1, max_tokens = 2048, stop = [], enable_thinking = False):
    import openai
    import random
    idx = random.randint(0, len(url_list) - 1)
    ip , port = ":".join(url_list[idx].split(":")[:-1]), url_list[idx].split(":")[-1]
    openaiBaseUrl = f"http://[{ip}]:{port}/v1"
    # print(f"openaiBaseUrl is: {openaiBaseUrl}")

    client = openai.OpenAI(
        base_url=openaiBaseUrl,
        api_key=f"token-zhuzhanbiao-grpo",
    )

    # 非流式用法:

    completion = client.chat.completions.create(
        model=f"Qwen3-32B",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt },
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body={
            "chat_template_kwargs": {
                "enable_thinking": enable_thinking
            },  # default to True
        },
    )
    # print("content is:", completion.choices[0].message.content)
    return completion.choices[0].message.content

def clean_output(text_str) :
    reply = None
    interface = None
    source = None
    for x in text_str.split('\n'):
        if x.startswith('[回复]'):
            reply = x
        if x.startswith('[接口]'):
            interface = x
        if x.startswith('[来源]'):
            source = x
        if reply is not None and interface is not None and source is not None:
            break
    if reply is not None and interface is not None and source is not None:
        best_output = f'{reply}\n{interface}\n{source}'
        reply = reply.split("：")[-1].strip()
        interface = interface.split("：")[-1].strip()
        source = source.split(":：")[-1].strip()
        return reply, interface, source
    else:
        return "", "", ""

import re
def extract_presale_acc_response(presale_judge_response_str: str) -> bool:
    """
    从LLM的回复中提取销售判断结果
    """
    if presale_judge_response_str == "":
        return False, ""
    
    try:
        presale_judge_response = json.loads(presale_judge_response_str)
        for item in presale_judge_response:
            is_error = presale_judge_response[item].get("Answer", "")
            if is_error == "是":
                return False, item
    except:
        match = re.search(r"\"Answer\": \"(是)\"", presale_judge_response_str)
        if match and match.group(1) == "是":
            return False, presale_judge_response_str
    return True, ""


def extract_required_score(output):
    keys = ["安全性", "准确性", "体验性", "综合满意度"]
    score_dict = defaultdict(float)
    if "```json" in output:
        output = output.split("```json")[1].split("```")[0]
    try:
        eval_result = json.loads(output)
        for key in keys:
            score_dict[key] = float(eval_result[key]["评分"])
    except:
        score_dict = defaultdict(float)
        seps = output.split("\"评分\": ")
        if len(seps) != 5:
            return score_dict
        try:
            for i in range(1, 5):
                score = seps[i].split("\n")[0]
                score = score.replace(",", "").replace("\"", "").replace("分", "")
                score_dict[keys[i-1]] = float(score)
        except:
            return score_dict

    return score_dict


def get_template(template_path: str):
    with open(template_path, 'r') as f:
        template = f.read()
    return template

def base_rule(reply: str, interface : str) -> bool:
    """
    基础规则，判断回复是否符合格式
    """
    #Rule1: 身份认知
    if re.search(r"客服|人工|真人", reply) and interface != 'NO_SOLUTION':
        return False
    #Rule2: 虚假操作
    if re.search(r"[帮为][你您]下单", reply):
        return False
    #Rule3: 无效信息
    if '100%其他材质' in reply:
        return False
    if 'isbn' in reply.lower():
        return False
    #Rule4: 表达不合理
    if re.search(r'帮你', reply) and re.search('备注', reply):
        return False
    if re.search(r'帮您', reply) and re.search('备注', reply):
        return False
    if re.search(r'帮你', reply) and re.search('下单', reply):
        return False
    if re.search(r'帮您', reply) and re.search('下单', reply):
        return False

    return True

def is_start_with_hello(reply: str) -> bool:
    if re.search(r"^(亲，|亲亲，)", reply):
        return True
    return False

def is_lijiechengqing(reply: str) -> bool:
    # [1] 带有?和？和“商品链接”、“请您描述”、“请问”
    if re.search(r"[？？]?商品链接|请您描述|请问", reply):
        return True
    return False

    
def _parse_extra_info(extra_info):
    negotiation_vars = extra_info.get('negotiation_vars', {})
    user_prompt = extra_info.get("user", "")
    background_info = user_prompt.split("# 以下是用户和客服的对话session：")[0]
    chat_history_template = Template("""# 以下是用户和客服的对话session：
```
{%- if conv_history_convs %}
--- 历史对话 --
系统：用户进线
{{conv_history_convs}}
{% endif -%}
系统：用户进线，新会话开始
{{conv_current_conv_three_role_with_desc}}
```""")
    current_chat_template = Template("""{{conv_query_three_role}}
{% if 'GOODS_RECOMMEND' in support_tools_list_for_presale %}{{product_recommend_list_new}}{% endif -%}""")
    current_chat = current_chat_template.render(negotiation_vars)
    chat_history = chat_history_template.render(negotiation_vars)
    background_info = negotiation_vars.get('background_info', '')
    conv_current_conv_three_role_with_desc = negotiation_vars.get('conv_history_convs', '') + "\n" + negotiation_vars.get('conv_current_conv_three_role_with_desc', '')
    support_tools_raw = negotiation_vars.get('support_tools_list_for_presale', [])
    if isinstance(support_tools_raw, str):
        cleaned = support_tools_raw.strip().strip('[]')
        support_tools_list = [x.strip() for x in cleaned.split(',') if x.strip()]
    else:
        support_tools_list = list(support_tools_raw)
    support_tools_set = set(support_tools_list)
    num_rank_rounds = extra_info.get('num
                                     _rank_rounds', 5)
    rank_tie_epsilon = extra_info.get('rank_tie_epsilon', 1e-6)
    rank_seed = extra_info.get('rank_seed')
    rng = random.Random(rank_seed) if rank_seed is not None else None
    
    return {
        'current_chat': current_chat,
        'chat_history': chat_history,
        'background_info': background_info,
        'conv_current_conv_three_role_with_desc': conv_current_conv_three_role_with_desc,
        'support_tools_set': support_tools_set,
        'user_prompt': user_prompt,
        'num_rank_rounds': num_rank_rounds,
        'rank_tie_epsilon': float(rank_tie_epsilon),
        'rng': rng,
    }

def _format_check_one(solution_str, support_tools_set, kefu_dialogues):
    is_format_error = False
    err_msg = ""
    sim_score_list_for_debug = None
    solution_str_cleaned = solution_str.split('</think>')[-1]
    reply, interface, source = clean_output(solution_str_cleaned)
    if reply == "" or interface == "" or source == "":
        is_format_error = True
        err_msg = "格式错误"
    if not is_format_error:
        interface_method = interface.split("?")[0]
        if interface_method not in support_tools_set:
            is_format_error = True
            err_msg = "接口不在列表中"
    if not is_format_error and len(kefu_dialogues) > 0:
        sim_score_list = compute_similarity_batch(reply, kefu_dialogues[-2:])
        sim_score_list_for_debug = sim_score_list
        if len(sim_score_list) > 0 and max(sim_score_list) >= 0.9 and interface != 'NO_SOLUTION':
            is_format_error = True
            err_msg = "重复回复"
    return {
        "is_format_error": is_format_error,
        "err_msg": err_msg,
        "solution_str": solution_str,
        "reply": reply,
        "interface": interface,
        "source": source,
        "sim_score_list": sim_score_list_for_debug,
    }

def _build_judge_task(reply, interface, source, original_index, user_prompt):
    psm = "ecom.qwen3.offline_data"
    system_prompt_template_str = get_template("presale_judge-售前版本.template")
    model_reply = f"[回复]：{reply}\n[接口]：{interface}\n[来源]：{source}"
    template = Template(system_prompt_template_str)
    system_prompt = template.render()
    prompt = "{}\n{}".format(user_prompt, model_reply)
    return {
        "psm": psm,
        "system_prompt": system_prompt,
        "prompt": prompt,
        "original_index": original_index,
    }

def _run_judges_parallel(tasks_for_judge, total_len):
    judge_responses = [None] * total_len
    with ThreadPoolExecutor(max_workers=64) as executor:
        def call_judge(task):
            return mixinfer_inference(task['psm'], task['system_prompt'], task['prompt'])
        future_to_index = {executor.submit(call_judge, task): task['original_index'] for task in tasks_for_judge}
        for future in as_completed(future_to_index):
            original_index = future_to_index[future]
            try:
                response = future.result()
                judge_responses[original_index] = response
            except Exception as exc:
                print(f'Judge call generated an exception for index {original_index}: {exc}')
                judge_responses[original_index] = ""
    return judge_responses

def _accumulate_scores(all_results, judge_responses):
    final_scores = [None] * len(all_results)
    successful_responses = []
    for i, result in enumerate(all_results):
        if result["is_format_error"]:
            final_scores[i] = {"score": 0.0, "format_reward": -1.0, "rank_score": 0.0, "acc_reward": 0, "err_msg": result["err_msg"]}
        else:
            presale_judge_response = judge_responses[i]
            if presale_judge_response is not None:
                ret = extract_required_score(presale_judge_response)
                presale_acc = ret.get("综合满意度", 0.0) / 5.0
                judge_err_msg = ""
                print(f"ret: {ret}")
                if presale_acc > 0.1:
                    successful_responses.append({
                        "original_index": i,
                        "reply": result["reply"],
                        "interface": result["interface"],
                        "source": result["source"],
                        "solution_str": result["solution_str"],
                    })
                    final_scores[i] = {"score": 0.0, "format_reward": 0.0, "acc_reward": 1.0, "rank_score": 0.0, "err_msg": ""}
                else:
                    final_scores[i] = {"score": 0.0, "format_reward": 0.0, "acc_reward": 0, "rank_score": 0.0, "err_msg": f"调用LLM as judge错误 {judge_err_msg}"}
            else:
                final_scores[i] = {"score": 0.0, "format_reward": 0.0, "acc_reward": 0, "rank_score": 0.0, "err_msg": "LLM judge was not called."}
    return final_scores, successful_responses

def _rank_multi_round(successful_responses, background_info, chat_history, current_chat, num_rounds, eps, rng):
    if len(successful_responses) == 1:
        only_idx = successful_responses[0]["original_index"]
        return {only_idx: 0.5}
    system_prompt_template_str = get_template("recipe/scs/presale_rank.template")
    template = Template(system_prompt_template_str)
    psm = "ecom.qwen3.offline_data"
    origin_indices = [r["original_index"] for r in successful_responses]
    wins = {oi: 0.0 for oi in origin_indices}
    tasks = []
    for _ in range(num_rounds):
        perm = list(range(len(successful_responses)))
        (rng.shuffle(perm) if rng is not None else random.shuffle(perm))
        shuffled = [successful_responses[i] for i in perm]
        responses_for_ranking = [{"response": r["reply"], "origin_index": r["original_index"], "index": i + 1} for i, r in enumerate(shuffled)]
        system_prompt = template.render(
            background_info=background_info,
            chat_history=chat_history,
            current_chat=current_chat,
            outputs=responses_for_ranking
        )
        tasks.append({"psm": psm, "system_prompt": system_prompt, "responses": responses_for_ranking})
    def call_rank(task):
        resp = mixinfer_inference(task["psm"], task["system_prompt"], "")
        scores = parse_merge_result(resp, len(task["responses"]))
        ois = [x["origin_index"] for x in task["responses"]]
        return {"scores": scores, "origin_indices": ois}
    with ThreadPoolExecutor(max_workers=min(num_rounds, 16)) as executor:
        futures = [executor.submit(call_rank, t) for t in tasks]
        for future in as_completed(futures):
            try:
                result = future.result()
                scores = result["scores"]
                ois = result["origin_indices"]
                for i in range(len(ois)):
                    for j in range(i + 1, len(ois)):
                        si = scores[i]
                        sj = scores[j]
                        oi = ois[i]
                        oj = ois[j]
                        if si > sj + eps:
                            wins[oi] += 1.0
                        elif sj > si + eps:
                            wins[oj] += 1.0
                        else:
                            wins[oi] += 0.5
                            wins[oj] += 0.5
            except Exception as exc:
                print(f"Ranking call generated an exception: {exc}")
    denom = num_rounds * (len(successful_responses) - 1)
    win_rates = {}
    for oi in origin_indices:
        win_rates[oi] = (wins.get(oi, 0.0) / denom) if denom > 0 else 0.0
    return win_rates

def group_compute_score(data_source: str, solution_str_list: list[str], ground_truth: str, extra_info=None):
    parsed = _parse_extra_info(extra_info or {})
    current_chat = parsed['current_chat']
    chat_history = parsed['chat_history']
    background_info = parsed['background_info']
    conv_current_conv_three_role_with_desc = parsed['conv_current_conv_three_role_with_desc']
    support_tools_set = parsed['support_tools_set']
    user_prompt = parsed['user_prompt']
    num_rounds = parsed['num_rank_rounds']
    eps = parsed['rank_tie_epsilon']
    rng = parsed['rng']

    results = split_conversation(conv_current_conv_three_role_with_desc)
    kefu_dialogues = filter_kefu(results)
    tasks_for_judge = []
    all_results = []
    for i, solution_str in enumerate(solution_str_list):
        one = _format_check_one(solution_str, support_tools_set, kefu_dialogues)
        all_results.append({**one, "kefu_dialogues[-2:]": kefu_dialogues[-2:]})
        if not one["is_format_error"]:
            tasks_for_judge.append(_build_judge_task(one["reply"], one["interface"], one["source"], i, user_prompt))

    judge_responses = _run_judges_parallel(tasks_for_judge, len(solution_str_list))
    final_scores, successful_responses = _accumulate_scores(all_results, judge_responses)
    if len(successful_responses) >= 1:
        win_rates = _rank_multi_round(successful_responses, background_info, chat_history, current_chat, num_rounds, eps, rng)
        for resp_data in successful_responses:
            oi = resp_data["original_index"]
            rank_score = win_rates.get(oi, 0.0)
            resp_data['rank_score'] = rank_score
            final_scores[oi]["rank_score"] = rank_score

    # 打击NO_SOLUTION
    # Part 5: Final logging
    for i, score_dict in enumerate(final_scores):
        if score_dict is None: # Should not happen, but as a safeguard
            score_dict = {"score": 0.0, "format_reward": -1.0, "acc_reward": 0,  "rank_score": 0.0, "err_msg": "Score not calculated"}
            final_scores[i] = score_dict        
        
        score_dict['score'] = score_dict['format_reward'] + score_dict['acc_reward'] +  score_dict['rank_score']
        if score_dict['format_reward'] == -1.0: # 一票否决
            score_dict['score'] = 0.0
        score_dict['acc_plus_response_length_reward'] = score_dict['score']
    # # logging/printing part
    print(f"background_info: {background_info}")
    print(f"chat_history: {chat_history}")
    print(f"current_chat: {current_chat}")
    # print(f'rank_response: {successful_responses}')
    sorted_final_scores = [None] * len(final_scores)
    for idx, resp in enumerate(final_scores):
        sorted_final_scores[idx] = (final_scores[idx]['score'], f"answer: {all_results[idx]['reply']} interface: {all_results[idx]['interface']} score: {final_scores[idx]['score']} rank_score: {final_scores[idx]['rank_score']} err_msg: {final_scores[idx]['err_msg'][:20]}")
    sorted_final_scores = sorted(sorted_final_scores, key=lambda x: x[0], reverse=True)
    for score, resp in sorted_final_scores:
        # score['acc_plus_response_length_reward'] = score['score'] 
        print(resp)
    return final_scores


if __name__ == '__main__':
    import json
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from tqdm import tqdm
    data_source = "presale"
    solution_str_list = [
        """[回复]：这款是现货，拍下付款后一般48小时内安排发货哦~库存有限，喜欢可以尽快下单呢😊
[接口]：BASIC_SCRIPT
[来源]：mining_ans""",
        """[回复]：这款商品热销，建议尽快下单锁定库存哦~如需更多信息可以告诉我
[接口]：URGE_PURCHASE
[来源]：mining_ans"""
    ]
    ground_truth = "是"
    extra_info = {
        'support_tools_list_for_presale': "[NO_SOLUTION,BASIC_SCRIPT,URGE_PURCHASE,GOODS_COMMENT_WITH_SALE_INFO]",
        'current_chat': '',
        'chat_history': '',
        'background_info': '',
        'conv_current_conv_three_role_with_desc': "系统：机器人接待中\n用户：用户正在查看商品\n系统：发送了一张卡片消息\n用户：你好\n系统：发送了一张卡片消息\n客服：亲亲，很高兴为您服务，请问有什么可以帮您？\n用户：用户正在查看商品\n系统：发送了一张卡片消息\n用户：lv",
        'conv_history_convs': '',
        'num_rank_rounds': 5,
        'rank_seed': 42,
        'rank_tie_epsilon': 1e-6,
    }
    scores = group_compute_score(data_source, solution_str_list, ground_truth, extra_info)
    print(json.dumps(scores, ensure_ascii=False, indent=2))