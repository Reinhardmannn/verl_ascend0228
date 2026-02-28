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

    
def group_compute_score(data_source: str, solution_str_list: list[str], ground_truth: str, extra_info=None):
    """
    A group version of compute_score that processes a list of solutions.
    """
    # Common info
    
    current_chat = extra_info['current_chat']
    chat_history = extra_info['chat_history']
    conv_current_conv_three_role_with_desc = extra_info.get('conv_history_convs', '') + "\n" + extra_info.get('conv_current_conv_three_role_with_desc', '')
    background_info = extra_info['background_info']
    results = split_conversation(conv_current_conv_three_role_with_desc)
    kefu_dialogues = filter_kefu(results)

    tasks_for_judge = []
    all_results = []

    # Part 1: Format checking for all solutions
    for i, solution_str in enumerate(solution_str_list):
        is_format_error = False
        err_msg = ""
        sim_score_list_for_debug = None
        solution_str_cleaned = solution_str.split('</think>')[-1]
        reply, interface, source = clean_output(solution_str_cleaned)

        # Rule1: 格式正确
        if reply == "" or interface == "" or source == "":
            is_format_error = True
            err_msg = "格式错误"
            # logger.info(f"格式错误: {solution_str_cleaned}")
            print(f"格式错误: {solution_str_cleaned}")

        # Rule2: 接口在列表中
        if not is_format_error:
            interface_method = interface.split("?")[0]
            if interface_method not in extra_info['support_tools_list_for_presale']:
                is_format_error = True
                err_msg = "接口不在列表中"
                # logger.info(f"接口不在列表中: {solution_str_cleaned}")
                print(f"接口不在列表中: {solution_str_cleaned}")

        # Rule3: 不可以使用违禁词
        # if not is_format_error and is_fake_advertising(reply):
        #     is_format_error = True
        #     err_msg = "包含违禁词"
        #     # logger.info(f"包含违禁词: {solution_str_cleaned}")
        #     print(f"包含违禁词: {solution_str_cleaned}")

        # Rule4: 基础规则不通过
        # if not is_format_error and not base_rule(reply, interface):
        #     is_format_error = True
        #     err_msg = "基础规则不通过"
        #     # logger.info(f"基础规则不通过: {solution_str_cleaned}")
        #     print(f"基础规则不通过: {solution_str_cleaned}")

        # Emoji check
        # if not is_format_error and len(kefu_dialogues) > 0:
        #     last_kefu_dialogue = kefu_dialogues[-1]
        #     emojis = extract_emojis(last_kefu_dialogue)
        #     reply_emoji = extract_emojis(reply)
        #     if len(set(emojis) & set(reply_emoji)) > 0 and interface != 'NO_SOLUTION':
        #         is_format_error = True
        #         err_msg = "包含重复emoji"
        #         logger.info(f"包含重复emoji: {solution_str_cleaned}")

        # # "hello" check
        # if not is_format_error and len(kefu_dialogues) > 0:
        #     last_kefu_dialogue = kefu_dialogues[-1]
        #     if is_start_with_hello(last_kefu_dialogue) and is_start_with_hello(reply) and interface != 'NO_SOLUTION':
        #         is_format_error = True
        #         err_msg = "连续回复亲亲，效果不好"
        #         logger.info(f"连续回复亲亲，效果不好: {solution_str_cleaned}")

        # Repetition check
        if not is_format_error and len(kefu_dialogues) > 0:
            sim_score_list = compute_similarity_batch(reply, kefu_dialogues[-2:])
            sim_score_list_for_debug = sim_score_list
            if max(sim_score_list) >= 0.9 and interface != 'NO_SOLUTION':
                is_format_error = True
                err_msg = "重复回复"
                # logger.info(f"重复回复: {solution_str_cleaned}")
                print(f"重复回复: {solution_str_cleaned}")



        all_results.append({
            "is_format_error": is_format_error,
            "err_msg": err_msg,
            "solution_str": solution_str,
            "reply": reply,
            "interface": interface,
            "source": source,
            "sim_score_list": sim_score_list_for_debug,
            "kefu_dialogues[-2:]": kefu_dialogues[-2:]
        })

        if not is_format_error:
            psm = "ecom.qwen3.offline_data"
            system_prompt_template_str = get_template("presale_judge.template")
            model_reply = f"[回复]：{reply}\n[接口]：{interface}\n[来源]：{source}"
            template = Template(system_prompt_template_str)
            system_prompt = template.render(
                background_info=background_info,
                chat_history=chat_history,
                current_chat=current_chat,
                model_reply=model_reply
            )
            prompt = ""
            tasks_for_judge.append({
                "psm": psm,
                "system_prompt": system_prompt,
                "prompt": prompt,
                "original_index": i
            })

    # Part 2: LLM judge for solutions that passed format checking
    judge_responses = [None] * len(solution_str_list)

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

    # Part 3: Calculate final scores
    final_scores = [None] * len(solution_str_list)
    successful_responses = []
    for i, result in enumerate(all_results):
        if result["is_format_error"]:
            final_scores[i] = {"score": 0.0, "format_reward": -1.0, "rank_score": 0.0, "acc_reward": 0, "err_msg": result["err_msg"]}
        else:
            presale_judge_response = judge_responses[i]
            if presale_judge_response is not None:
                presale_acc, judge_err_msg = extract_presale_acc_response(presale_judge_response)
                if presale_acc:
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

    origin_successful_responses = successful_responses.copy()
    scores_result = [0] * len(successful_responses)
    # #
    # not_no_solution_response= [r for r in successful_responses if r["interface"] != 'NO_SOLUTION']
    # no_solution_response = [r for r in successful_responses if r["interface"] == 'NO_SOLUTION']
    # if len(not_no_solution_response) > 0:
    #     successful_responses = not_no_solution_response
    
    # # 如果successful_responses 包含非NO_SOLUTION 接口的回复，去掉NO_SOLUTION接口的回复，如果都是NO_SOLUTION接口的回复， 保留第一个
    # no_lijiecheng_response = [ r for r in successful_responses if not is_lijiechengqing(r["reply"])]
    # lijiechengqing_response = [ r for r in successful_responses if is_lijiechengqing(r["reply"])]
    # if len(no_lijiecheng_response) > 0:
    #     successful_responses = no_lijiecheng_response
   
    # # 如果全是lijiechengqing接口的回复， 保留原始的结果进行打分
    # if len(lijiechengqing_response) == len(origin_successful_responses) :
    #     successful_responses = origin_successful_responses
    # # 如果全是NO_SOLUTION 直接给模型打0.2分
    # elif len(no_solution_response)  == len(origin_successful_responses):
    #     successful_responses = []
    #     for i, resp_data in enumerate(no_solution_response):
    #         original_index = resp_data["original_index"] 
    #         resp_data['rank_score'] = 0.2   # 如果全部都是no_solution给模型打0.2分
    #         final_scores[original_index]["rank_score"] = 0.2   # 如果全部都是no_solution给模型打0.2分
        
    # # Part 4: Rank successful responses
    # elif len(lijiechengqing_response) + len(no_solution_response) == len(origin_successful_responses):
    #     successful_responses = origin_successful_responses
    
    if len(successful_responses) >= 1:
        psm = "ecom.qwen3.offline_data"
        system_prompt_template_str = get_template("recipe/scs/presale_rank.template")
        template = Template(system_prompt_template_str)
        responses_for_ranking = [{"response": r["reply"], "origin_index" : r["original_index"], "index" : i + 1} for i, r in enumerate(successful_responses)]
        system_prompt = template.render(
            background_info=background_info,
            chat_history=chat_history,
            current_chat=current_chat,
            outputs=responses_for_ranking
        )
        # 
        prompt = ""
        ranking_response = mixinfer_inference(psm, system_prompt, prompt)
        scores_result = parse_merge_result(ranking_response, len(responses_for_ranking))
        for i, resp_data in enumerate(successful_responses):
            original_index = resp_data["original_index"]
            score = scores_result[i]
            # length_value = rank_score  / len(resp_data['solution_str'])
            # score =  0.8 * rank_score + 0.2 * length_value 
            resp_data['rank_score'] = score 
            final_scores[original_index]["rank_score"] = score 
        # 输出
        # 输出答案按照rank——score 逆序输出
        successful_responses = sorted(successful_responses, key=lambda x: x['rank_score'], reverse=True)
        for resp in successful_responses:
            print(f"rank_score: {resp['rank_score']}, reply: {resp['reply']}")

    # 打击NO_SOLUTION
    # Part 5: Final logging
    for i, score_dict in enumerate(final_scores):
        if score_dict is None: # Should not happen, but as a safeguard
            score_dict = {"score": 0.0, "format_reward": -1.0, "acc_reward": 0,  "rank_score": 0.0, "err_msg": "Score not calculated"}
            final_scores[i] = score_dict        
        
        score_dict['score'] = score_dict['format_reward'] + score_dict['acc_reward'] * score_dict['rank_score']
        if score_dict['format_reward'] == -1.0: # 一票否决
            score_dict['score'] = 0.0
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
        print(resp)
    return final_scores

def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info=None) -> float:
    is_format_error = False
    solution_str = solution_str.split('</think>')[-1]

    reply, interface, source = clean_output(solution_str)
    # Rule1: 格式正确
    err_msg = ""
    if reply == "" or interface == "" or source == "":
        is_format_error = 1 # 1. 格式错误
        logger.info(f"格式错误: {solution_str}")
        print(f"格式错误: {solution_str}")
        err_msg = "格式错误"
    
    # Rule2: 接口在列表中
    interface_method = interface.split("?")[0]
    if interface_method not in extra_info['support_tools_list_for_presale']:
        is_format_error = 1 # 2. 接口不在列表中
        logger.info(f"接口不在列表中: {solution_str}")
        print(f"接口不在列表中: {solution_str}")
        err_msg = "接口不在列表中"
    
    # # Rule3: 不可以使用违禁词
    # if is_fake_advertising(reply):
    #     is_format_error = 1 # 3. 包含违禁词
    #     logger.info(f"包含违禁词: {solution_str}")
    #     print(f"包含违禁词: {solution_str}")
    #     err_msg = "包含违禁词"
    
    # # Rule4: 基础规则不通过
    # if base_rule(reply, interface) is False:
    #     is_format_error = 1 # 4. 基础规则不通过
    #     err_msg = "基础规则不通过"
    #     logger.info(f"基础规则不通过: {solution_str}")
    #     print(f"基础规则不通过: {solution_str}")
            
    current_chat = extra_info['current_chat']
    chat_history = extra_info['chat_history']
    conv_current_conv_three_role_with_desc = extra_info.get('conv_history_convs', '')  +"\n" +extra_info.get('conv_current_conv_three_role_with_desc', '')
    background_info = extra_info['background_info']
    results = split_conversation(conv_current_conv_three_role_with_desc)
    kefu_dialogues = filter_kefu(results)
    if len(kefu_dialogues) > 0 :
        last_kefu_dialogue = kefu_dialogues[-1]
        emojis = extract_emojis(last_kefu_dialogue)
        reply_emoji = extract_emojis(reply)
        if len(set(emojis) & set(reply_emoji)) > 0 and interface != 'NO_SOLUTION':
            is_format_error = 1
            print(f"包含重复emoji: {solution_str}")
            err_msg = "包含重复emoji"
            
    if len(kefu_dialogues) > 0 :
        last_kefu_dialogue = kefu_dialogues[-1]
        if is_start_with_hello(last_kefu_dialogue) and is_start_with_hello(reply) and interface != 'NO_SOLUTION':  
            is_format_error = 1
            print(f"连续回复亲亲，效果不好: {solution_str}")
            err_msg = "连续回复亲亲，效果不好"

    # 重复性检测
    if len(kefu_dialogues) > 0:
        sim_score_list = compute_similarity_batch(reply, kefu_dialogues[-2:])
        if max(sim_score_list) >= 0.75 and interface != 'NO_SOLUTION':
            is_format_error = 1
            err_msg = "重复回复"
       
    
    acc_reward = 0 
    # Role4: 调用LLM as judge
    if is_format_error is False:
        psm = "ecom.qwen3.offline_data"
        system_prompt = get_template("presale_judge.template")
        model_reply = f"[回复]：{reply}\n[接口]：{interface}\n[来源]：{source}"
        template = Template(system_prompt)
        system_prompt = template.render(background_info=background_info,  chat_history= chat_history, current_chat = current_chat , model_reply = model_reply)
        prompt = ""
        presale_judge_response = mixinfer_inference(psm, system_prompt, prompt)
        logger.info(f"presale_judge_response: {presale_judge_response}")
        # print(f"presale_judge_response: {presale_judge_response}")
        presale_acc, err_msg = extract_presale_acc_response(presale_judge_response)
        if presale_acc:
            acc_reward = 1
        else:
            err_msg = f"调用LLM as judge错误 {err_msg}"
        # 记录错误回复
        
    format_reward = -1.0 if is_format_error else 0.0

    final_score = format_reward + acc_reward
    
    print(f"background_info: {background_info}")
    print(f"chat_history: {chat_history}")
    print(f"current_chat: {current_chat}")
    print(f"solution_str: {solution_str}")
    print(f"format_reward: {format_reward}")
    print(f"acc_reward: {acc_reward}")
    print(f"final_score: {final_score}")
    print("错误原因：", err_msg)
    if err_msg == '重复回复':
        print(reply)
        print(kefu_dialogues[-2:])
        print(sim_score_list)
    print("=====" * 50)
    return final_score



if __name__ == '__main__':
    # 改为多线程调用
    import threading
    import time
    import random
    import json
    from tqdm import tqdm
    from concurrent.futures import ThreadPoolExecutor, as_completed
    
    data_source = "presale"
    solution_str = """[回复]：这款是现货，拍下付款后一般48小时内安排发货哦~库存有限，喜欢可以尽快下单呢😊
[接口]：BASIC_SCRIPT
[来源]：mining_ans"""
    ground_truth = "是"
    extra_info = {'support_tools_list_for_presale': "[NO_SOLUTION,BASIC_SCRIPT,URGE_PURCHASE,GOODS_COMMENT_WITH_SALE_INFO]" ,
                  "current_chat" : '', "chat_history" : """""", 'background_info' : "", "conv_current_conv_three_role_with_desc": """系统：机器人接待中
用户：用户正在查看商品
系统：发送了一张卡片消息
用户：你好
系统：发送了一张卡片消息
客服：亲亲，很高兴为您服务，请问有什么可以帮您？
用户：用户正在查看商品
系统：发送了一张卡片消息
用户：lv""", "conv_history_convs": ""}
    score = compute_score(data_source, solution_str, ground_truth, extra_info)
    tasks = [
        {
            "data_source": data_source,
            "solution_str": solution_str,
            "ground_truth": ground_truth,
            "extra_info": extra_info
        }
    ] * 1
    with ThreadPoolExecutor(max_workers=64) as executor:
        futures = [executor.submit(compute_score, **p) for p in tasks]
        scores = []
        for future in tqdm(as_completed(futures), total=len(futures), desc="Computing scores"):
            scores.append(future.result())