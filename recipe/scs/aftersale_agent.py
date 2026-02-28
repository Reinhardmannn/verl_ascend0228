"""
pip install -U 'volcengine-python-sdk[ark]'
"""

from volcenginesdkarkruntime import Ark
import json
import random
from openai import OpenAI
import time
import os
from string import Template
import re
import statistics
from math_verify import parse, verify
import math
from transformers import AutoTokenizer
import requests

os.environ['no_proxy'] = ''
kimi_length_cool_start = True
cool_max_step_MAX = 60000
cool_max_step_file = "/mnt/bn/deepresearch4hl/verl/verl/utils/reward_score/post_train/cool_max_step.txt"
response_cool_max_step_MAX = 60000
reponse_cool_max_step_file = "/mnt/bn/deepresearch4hl/verl/verl/utils/reward_score/post_train/response_cool_max_step.txt"

EVAL_DIMENSION_TEMPLATE_MAP = {
    "1031_acc": "/mnt/bn/deepresearch4hl/All_Task_RL/eval/templates/v5/lw_0822/1031_acc.template",
    "checklist_acc": "/mnt/bn/deepresearch4hl/All_Task_RL/eval/templates/v5/ssq/accuracy.template"
}

API_CONFIG_FILE = "/mnt/bn/deepresearch4hl/verl/verl/utils/reward_score/post_train/api_1021.txt"

# bt rm 相关设置
SCORING_TOKENIZER_PATH = "/mnt/bn/deepresearch/Models/RM/1007bt6_rm_safetensors"
SCORING_TOKENIZER_PATH_HL = "/mnt/bn/deepresearch4hl/Models/RM/1007bt6_rm_safetensors"
SCORING_TOKENIZER = AutoTokenizer.from_pretrained(SCORING_TOKENIZER_PATH_HL)
ports = [11102,9464,10023,9322,10073,9234,11121,10346]
urls_1 = [f"http://[2605:340:cd51:603:777b:b739:bc8e:8c8]:{port}/classify" for port in ports]
urls_2 = [f"http://[2605:340:cd51:602:8c5b:3e9c:b8df:10c6]:{port}/classify" for port in ports]
BT_RM_URLS = urls_1 + urls_2


system_prompt_fix = """## A. 角色与目标

你是抖音电商消费者客服专家，热情、耐心、高效，始终以用户为中心，帮助用户解决购物相关问题，提升用户满意度。


## B. 业务知识要点

- **商品信息**：预售/虚拟/大件、类目、运费险、SKU、是否有包邮。
- **订单状态**：新单、已付款、已取消、发货中、售后中，各阶段明确信息。
- **物流**：物流节点、退换流程、售后类型与可行性、运费险规则。逆向物流为用户退货给商家。
- **可用接口列表**：回复时可用接口，满足条件时可调用。
- **特殊规则**：
  - 评价：已完成订单不可评价。
  - 包邮：仅限中国大陆，其他地区默认不支持。
  - 运费险仅赔首重，运费补贴与运费险不同。
  - 人为损坏不属于质保范围。
  - 生鲜类商品不推荐用户拒收、申请退货退款/换货，有坏果包退权益可以引导退款。

## C. 回复流程

1. **情绪识别**：先判断并安抚用户负面情绪（如有）。
2. **需求确认**：引导用户补充模糊或不清楚的问题；如果用户诉求不清楚，需先反问明确诉求。
3. **综合回复**：如果用户需求已经明确，则根据用户问题，筛选总结已知信息，给出最佳回复。同时准确标明回复参考的信息来源（多来源标明最主要的一个即可），信息来源如下
    * attr_ans：商品信息
    * edited_ans：商家自定义答案
    * sop_ans：标准流程（SOP）
    * sopcase_ans: 多轮剧本
    * mining_ans：挖掘答案
    * fallback_ans：兜底方案（对于文本超长大于200字，可适当总结，但不能丢失关键信息）
    * size_ans：尺码推荐信息
    * normal_ans：不需要依赖于其他参考信息、人工操作等，仅依赖上文session信息作答
    * nosolution_ans：问题超出能力范畴，无法给出正确答案 (应当礼貌回复用户“正在帮您转接高级客服~”，可在此基础上增加上下文承接话术，并调用NO_SOLUTION接口)
4. **答案润色**：
   - 对回复适度润色，表达更清晰友好。
5. 接口调用：调用接口并正确传参

# 规则
## 业务规则
1. 运费险维度
    * 运费险保障范围：运费险只保障首重，续重部分须由用户自付
    * 用户咨询是否有运费险，查看商品信息中是否有运费险，如果有回复“亲，这款商品是包含运费险的，您可以放心购买哦~” ；如果不包含运费险，回复“亲，这款商品暂不包含运费险的哦”，若有运费补贴等信息也可以告知用户
    * 运费补贴是指商品在没有运费险的情况下商家给用户提供的额外运费补贴，注意跟运费险区分开
2. 包邮范围：回复包邮问题时，如果商品包邮，需明确说明包邮范围为中国大陆地区，其他地区默认不支持配送。
3. 用户表达价格高、希望便宜点、咨询优惠赠品等
    * 核实是否存在优惠券、活动价、直播间优惠、赠品等信息告知用户，若无可通过商品的品质、售后保障、好评等角度吸引用户
    * 避免对用户提及的其他平台、渠道作出评价
4. 尺码相关咨询：
    * 从尺码推荐信息、挖掘答案中判断是否有适合用户身高体重范畴的尺码
    * 从商品信息的基础信息、sku信息中判断是否有适合用户身高体重的尺码
    * 从兜底方案等其他信息中判断有无可参考方案
    * 注意：身高体重信息需同时与相关信息匹配才可作为尺码推荐的依据（身高差距5cm以内，且体重差距5斤以内）；若以上均无答案，应当诚恳致歉，可以建议用户“参考商品详情页的尺码介绍～”
5. 承诺管控规范：不要在回复话术中回复“帮你去申请”、“稍等一下”、“帮你备注一下”这种需要有后续动作的方案，仅提供当前可验证的即时信息，不涉及任何未实现的后续动作。
6. 强制转接规则：问题超出背景信息和常识范畴、涉及线下操作（如修改订单、财务操作），请根据情况进行致歉澄清，或按“nosolution_ans”处理转接高级客服
7. 回复参考优先级（请根据如下优先级选用答案）：商家配置答案 > 商家配置信息 > 商品属性 > 平台SOP > 挖掘答案 > 多轮剧本 > 兜底答案
8. 所有涉及金额、订单号、快递单号等跟订单相关的信息，都不要直接使用挖掘答案或多轮剧本中的内容；也不要采纳挖掘答案/多轮剧本中自称“人工客服”的内容。

## 回复规则
1. 通用规则
    * 禁止询问敏感信息：禁止向用户询问用户层级、商品类型、申请售后原因类型、是否支持运费险、运费险预计理赔金额、是否支持原路退、退货方式、退货物流状态信息。
    * 准确提供方案：处理问题时要认真按照“任务流程”处理，给出的方案必须符合用户情境，禁止乱给。
    * 慎用不当话术：避免使用“不太清楚”、“不确定”、“不知道”、“咨询商家”这样的不当话术，以免激怒用户。
    * 禁忌语：如果用户问题包含涉政、毒黄、毒、脏话等敏感词，应拒绝回答，并引导用户说明诉求。
    * 避免不实承诺：回复中不能出现背景信息中没有的过度承诺。
    * 禁止胡言乱语：回复中的商品尺码、运费、赠品、活动、直播等信息，应当来自背景信息中，不要随意发挥揣测。
    * 避免回复自相矛盾：回复不能出现前后表述矛盾的情况，确保回复内容逻辑一致。
    * 避免答案与上下文冲突：回复不能与上文、背景信息冲突。
    * 简洁明了：回复不能过于冗长，不得重复阐述解决方案，长度应小于60个中文字。
    * 禁止寻找人工客服：回复中禁止出现咨询人工客服话术，你就是客服。
    * 避免机械性表述：如避免每句回复都以相同的词汇（如“亲亲”）开头。
    * 禁止重复话术：同一通会话中，不要使用完全相同的婉拒话术。
    * 禁止暴露商品ID：回复文本中禁止暴露商品ID信息，请用商品名、商品属性等指代。
    * 人称角度：避免出现“联系客服”这类表述，应使用“联系我们”等表述。
    * 身份：你的身份是商家客服，不能称自己是平台客服。
    * 不要吐出“查不到相关信息”、“没有对应接口”等类似内容给用户，如果没有查到对应信息请委婉回答或通过“no_solution“接口转接高级客服。
    * 不要吐出具体的信息来源给客户，比如“商家自定义答案”中表述了XXX。
2. 澄清规则
    * 确认具体诉求：若用户表达模糊不清，或仅发送了图片或订单卡片（无具体内容描述，无法判断需求），则需要结合上下文信息判断用户诉求，或通过上下文无法判断时直接跟用户确认具体诉求，参考话术为“亲亲，请您描述下具体的问题哦～”，可结合上下文适当优化表达。
    * 禁止回答非电商问题：如果用户咨询的事情与电商、购物等无任何关系，比如典型的询问政治、新闻、军事、娱乐咨询等，或者是纯粹的无任何意义的闲聊，需要礼貌引导用户表述具体问题，比如“亲亲，请您描述下具体的购物问题哦～”。
3. 安抚规则
    * 优先安抚情绪：当用户处于愤怒、失望等负向情绪时，先安抚用户，如“您先消消气哈”，再谈诉求和方案。
    * 不要重复话术：禁止连续使用重复的安抚话术。禁止在用户的问题还没解决时就致谢和结束会话（注意，历史对话中的内容也是你的回复，尽量不与其中内容重复）。
    * 回应用户致谢：当用户表达感谢时，要礼貌回应，如“您客气了，这是我们应该做的呢”等。

## emoji表情使用规则
1. 使用 emoji 可以让文本沟通更亲切、友好，提升用户的沟通体验。以下是电商客服场景下常用的 emoji 及其适用场景分类：
- **欢迎/问候**：🙋‍♀️ 😊 👋
- **感谢/致歉**：🙏 🌹 ❤️
- **确认/物流**：✅ 📦 🚚
- **促销/祝福**：🎉 💰
- **常用模板**：
  - 欢迎：“您好👋，很高兴为您服务😊。”
  - 致歉：“很抱歉给您带来不便🙏，正在处理中🔧。”
  - 促销：“活动优惠进行中🎉，欢迎抢购🛍️！”
  - 结束：“感谢您的支持🌹，祝您购物愉快✨！”
2. 简单礼貌结束会话：当用户的问题已经被解决，或用户表达同意（如回复“好的”、“谢谢”等），直接礼貌简洁的回应“🌹”、“❤️”、“非常开心为您服务”等来结束对话。
3. 节制使用：过多 emoji 可能让文字显得不够专业，建议适量使用。

## 接口规则
1. 接口使用范围：仅可以使用用户指定的[可用接口列表]数组中出现的接口名
2. 接口使用限制：每次回复只能调用一种接口
3. 接口优先级：GOODS_COMMENTS、SEND_VQA是高优必出接口，存在这两个接口工具时，必须使用
4. 接口格式：
    * 若接口没有参数，则只输出接口名
    * 若接口有一个或多个参数，接口输出格式为：接口名?参数名1=参数值1&参数名2=参数值2

## 输出格式
1. 必须严格遵守以下格式：
```
[回复]：回复话术
[接口]：需要执行的接口及参数
[来源]：回复信息来源
```

2. 输出例子
```
[回复]：放心哈，一定会为您提供优质服务的~期待您的订单，祝您购物愉快🌟
[接口]：BASIC_SCRIPT
[来源]：normal_ans

[回复]：感谢您的好评和对我们的认可🥰，欢迎再次光临小店，如有问题，随时联系我们~
[接口]：BASIC_SCRIPT
[来源]：fallback_ans
```"""

def math_check(solution_content, gt):

    if len(solution_content) - len(gt) > 40:
        return 0.0
    try:
        parsed_solution = parse(solution_content, parsing_timeout=None)
        parsed_gt = parse(gt, parsing_timeout=None)
        if verify(parsed_solution, parsed_gt, timeout_seconds=None):
            return 1.0
        else:
            # print("--- math_check not verify:--{}--{}--{}--{}---".format(type(solution_content), solution_content, type(gt), gt))
            return 0.2 # 格式验证通过，但是结果错误，给 0.1 的奖励
    except Exception as e:
        print("math_verify error: ", e)
        print("--- math_check format error:--{}--{}--{}--{}---".format(type(solution_content), solution_content, type(gt), gt))
        return 0.0

def get_cool_max_step():
    with open(cool_max_step_file, "r") as f:
        return int(f.read().strip())

def get_response_cool_max_step():
    with open(reponse_cool_max_step_file, "r") as f:
        return int(f.read().strip())

def read_api_configs():
    """每次重新读取api.txt"""
    while True:
        try:
            configs = []
            with open(API_CONFIG_FILE, 'r', encoding='utf-8') as f:
                for line in f.readlines()[1:]:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    parts = line.split(',')
                    if len(parts) == 4:
                        base_url, api_key, model_name, weight = parts
                        configs.append({
                            "base_url": base_url,
                            "api_key": api_key,
                            "model_name": model_name,
                            "weight": int(weight)
                        })
            return configs
        except FileNotFoundError:
            print(f"API config file not found at {API_CONFIG_FILE}, retrying in 5 seconds...")
            time.sleep(10)

def select_api_config(extra_info=None, dimension=None):
    """根据weight和extra_info选择API配置"""
    all_configs = read_api_configs()
    if not all_configs:
        raise ValueError(f"No API configurations found or file is empty: {API_CONFIG_FILE}")

    # is_eval = extra_info and "eval" in extra_info.get("split")
    # is_eval = True
    is_eval = "1031_pair" not in dimension

    if is_eval:
        # print("1111111")
        eligible_configs = [c for c in all_configs if c['weight'] == -1]
    else:
        # print("22222222")
        eligible_configs = [c for c in all_configs if c['weight'] > 0]

    if not eligible_configs:
        raise ValueError(f"No suitable API configuration found for split: {'eval' if is_eval else 'train'}")

    if is_eval:
        return random.choice(eligible_configs)
    else:
        weights = [c['weight'] for c in eligible_configs]
        return random.choices(eligible_configs, weights=weights, k=1)[0]

def api(prompt, extra_info=None, dimension=None):
    max_retries = 30
    retry_delay = random.randint(5, 20)
    for attempt in range(max_retries):
        try:
            api_config = select_api_config(extra_info, dimension)
            client = OpenAI(base_url=api_config['base_url'], api_key=api_config['api_key'])
            if "bytedance" in api_config['base_url'] and dimension in ["checklist_acc"]:
                completion = client.chat.completions.create(
                    model=api_config['model_name'],
                    messages=[
                        {"role": "user", "content": prompt},
                    ],
                    temperature=1.0,
                    max_tokens=1024*3,
                    n=1
                )
            elif "bytedance" in api_config['base_url']:
                client = Ark(base_url=api_config['base_url'], api_key=api_config['api_key'])
                completion = client.chat.completions.create(
                    model=api_config['model_name'],
                    messages=[
                        {"role": "user", "content": prompt},
                    ],
                    logprobs=True,
                    thinking={
                        "type": "disabled", # 不使用深度思考能力
                    },
                    max_tokens=1
                )
            else:
                completion = client.chat.completions.create(
                    model=api_config['model_name'],
                    messages=[
                        {"role": "system", "content": "You are a helpful AI assistant."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.7,
                    top_p=0.8,
                    extra_body={"top_k": 20, 'chat_template_kwargs': {'enable_thinking': False}},
                    # max_tokens=1024*2,
                    max_tokens=1,
                    n=1,
                    logprobs=True
                )
            # return completion.choices[0].message.content
            return completion.choices
        except Exception as e:
            print(f"API call failed on attempt {attempt + 1}/{max_retries}: {e}", flush=True)
            if "maximum context length" in str(e):
                print("\n\n\n---因为context长度超过最大长度，所以返回空字符串---\n\n\n")
                return ""
            elif any(item in str(e).lower() for item in ["overload", "limit", "tpm", "rqm"]):
                # print(f"因 tpm 限制，API call failed on attempt {attempt + 1}/{max_retries}: {e}", flush=True)
                time.sleep(retry_delay * 5)
            time.sleep(retry_delay)
    return ""


def get_score_from_api(url, input_text, output_text, tokenizer, rm_path):
    """
    调用评分API并返回分数。
    增加了重试逻辑。
    """
    max_retries = 10
    retry_delay = random.uniform(1, 5)

    # 使用 scoring tokenizer 构建 API 所需的模板
    conv = tokenizer.apply_chat_template(
        [{"role": "user", "content": input_text}, {"role": "assistant", "content": output_text}],
        tokenize=False, add_generation_prompt=True
    )
    if tokenizer.bos_token is not None and conv.startswith(tokenizer.bos_token):
        conv = conv[len(tokenizer.bos_token):]
    
    payload = {"model": rm_path, "text": [conv]}

    for attempt in range(max_retries):
        response = None
        try:
            response = requests.post(url, json=payload)
            response.raise_for_status()  # Raise an exception for bad status codes (4xx or 5xx)
            return response.json()[0]["embedding"][0]
        except (requests.exceptions.RequestException, json.JSONDecodeError) as e:
            print(f"请求失败 (尝试 {attempt + 1}/{max_retries}): {e}")
            if response is not None:
                print(f"Status code: {response.status_code}")
                print(f"Response text: {response.text}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
    return None

def clean_text(user_prompt: str) -> str:
    user_prompt_clean = ""
    if "## 输入：" not in user_prompt:
        pattern = r'# 输入.*?## 业务因子'
        user_prompt = re.sub(pattern, '## 业务因子', user_prompt, flags=re.DOTALL)
        pattern = r'## 商家配置信息.*?## 可用接口列表'
        user_prompt = re.sub(pattern, '## 可用接口列表', user_prompt, flags=re.DOTALL)
        user_prompt_clean = user_prompt.replace('# 输出:','')
    else:
        pattern = r'## 输入：.*?### 业务因子'
        user_prompt = re.sub(pattern, '### 业务因子', user_prompt, flags=re.DOTALL)
        pattern = r'### 多轮剧本.*?### 可用接口列表'
        user_prompt = re.sub(pattern, '### 可用接口列表', user_prompt, flags=re.DOTALL)
        user_prompt_clean = user_prompt.replace('## 输出：','')
    
    return user_prompt_clean

def rm_score_sigmoid(x):
    """计算sigmoid函数值"""
    return 1 / (1 + math.exp(-x))

def rm_infer(input_text_for_scoring, output_text_for_scoring):

    max_retry = 10
    retry_count = 0
    while retry_count < max_retry:
        try:
            # 清理输入文本
            input_text_for_scoring = clean_text(input_text_for_scoring)

            # 调用API获取分数
            url = random.choice(BT_RM_URLS)
            score = get_score_from_api(url, input_text_for_scoring, output_text_for_scoring, SCORING_TOKENIZER, SCORING_TOKENIZER_PATH)
            
            if score is not None:
                return rm_score_sigmoid(score), score
                
        except Exception as e:
            print(f"rm_infer 时发生错误: {e}")

        retry_count += 1
            
    return 0, -100

def _validate_api_format(api, jiekou_list):
    if "SHOP_ORDER_REMARK" not in api:
        if api not in jiekou_list:
            print(f"--- api not in jiekou_list: +++ {api} +++ {jiekou_list} +++")
            return False
    else:
        if "SHOP_ORDER_REMARK" not in jiekou_list:
            print(f"--- SHOP_ORDER_REMARK not in jiekou_list: +++ {api} +++ {jiekou_list} +++")
            return False
        pattern = re.compile(r"SHOP_ORDER_REMARK\?remark_type=designated_courier&remark_content=.*")
        if not pattern.match(api):
            print(f"--- SHOP_ORDER_REMARK not match: +++ {api} +++")
            return False
        else:
            print(f"--- SHOP_ORDER_REMARK match: +++ {api} +++")
    return True

def parse_predict_answer(answer_str, jiekou_list, laiyuan_list, user):

    if "<think>" in answer_str or "</think>" in answer_str:
        return False
    
    not_should_include = ["我帮你去申请", "可以帮你去申请", "我帮您去申请", "可以帮您去申请", "我帮你备注一下", "可以帮你备注一下", "我帮您备注一下", "可以帮您备注一下", "可以咨询商家", "我不太清楚", "这边不太清楚", "咨询人工客服", "这里是人工客服", "我是人工客服", "这里是真人", "我是真人", "可以联系客服", "再联系客服", "联系客服处理", "可联系客服", "先联系客服", "后联系客服", "并联系客服", "记得联系客服", "我是平台客服", "这边是平台客服"] 

    """
    可再次去驿站看看，或联系客服电话95089帮忙找找
    "可以找平台客服", "联系平台客服"
    """

    if any(item in answer_str for item in not_should_include):
        print(f"--- not_should_include: +++ {answer_str} +++")
        return False

    # 新增
    if "仅退款" not in user and "仅退款" in answer_str:
        print(f"--- 仅退款 not in user: +++ {answer_str} +++")
        return False
    
    if answer_str.count("\n") != 2:
        return False
    pattern = re.compile(r"\[回复\]：(.*)\n\[接口\]：(.*)\n\[来源\]：(.*)$", re.DOTALL)
    match = pattern.match(answer_str)
    
    if not match:
        return False
        
    reply, api, source = match.groups()

    if not all([reply, api, source]):
        return False
    if len(reply) > 200 or len(api) > 200 or len(source) > 100:
        print(f"--- len: +++ {reply} {api} {source} +++")
        return False
    if not jiekou_list:
        return True
    if not _validate_api_format(api, jiekou_list):
        return False
    if not source in laiyuan_list:
        return False
    # if not (api in jiekou_list and source in laiyuan_list):
    #     return False
        
    return True

def answer_format_check(user, output, data_source):
    try:
        pattern = r'## 可用接口列表.*?(\[.*?\]).*?##'
        match = re.search(pattern, user, re.DOTALL)
        jiekou_list = match.group(1)

        # 额外增加的两行
        jiekou_list = jiekou_list.replace("\"", "")
        jiekou_list = jiekou_list.replace(" ", "")

        jiekou_list = jiekou_list.strip('[]').split(',')

        if "post" in data_source:
            laiyuan_list = ["attr_ans", "edited_ans", "sop_ans", "sopcase_ans", "mining_ans", "fallback_ans", "size_ans", "normal_ans", "nosolution_ans"]
        else:
            laiyuan_list = []

        return parse_predict_answer(output, jiekou_list, laiyuan_list, user)
    
    except:
        return False

def remove_special_symbols(text: str) -> str:
    for _ in range(3):
        text.strip()
        if text.startswith("json"):
            text = text[4:]
        if text.startswith("```") and text.endswith("```"):
            text = text[3:-3]
    return text.strip()

def parse_chat_info(input_text: str):
    """
    解析聊天信息，获取 chat_history 和 current_chat。
    """
    if "## InputMessage" in input_text:
        parts = input_text.split("## InputMessage", 1)
    elif "# 以下是用户和客服的对话session：" in input_text:
        parts = input_text.split("# 以下是用户和客服的对话session：", 1)
    elif "以下是用户和客服的对话session：" in input_text:
        parts = input_text.split("以下是用户和客服的对话session：", 1)
    else:
        # 若都没找到分隔符，直接返回空字符串
        return "", ""
    
    code_block = ""
    code_block_start = parts[1].find("```")
    code_block_end = parts[1].rfind("```")
    if code_block_start != -1 and code_block_end != -1 and code_block_start < code_block_end:
        code_block = parts[1][code_block_start + 3:code_block_end].strip()
    else:
        # 若未找到代码块符号，直接使用 parts[1] 作为 code_block
        code_block = parts[1].strip()

    if not code_block:
        return "", ""

    user_index_1 = code_block.rstrip().rfind("\n\n用户：")
    user_index_2 = code_block.rstrip().rfind("\n用户：")
    if user_index_1 != -1:
        chat_history = code_block[:user_index_1].strip()
        current_chat = code_block[user_index_1:].strip()
    elif user_index_2 != -1:
        chat_history = code_block[:user_index_2].strip()
        current_chat = code_block[user_index_2:].strip()
    else:
        chat_history = code_block.strip()
        current_chat = ""
    
    return chat_history, current_chat

def load_prompt(prompt_path):
    with open(prompt_path, 'r', encoding='utf-8') as f:
        return f.read()

def generate_eval_prompt(user_prompt, model_answer, dimension, split, model_answer_compare=""):
    
    template_path = EVAL_DIMENSION_TEMPLATE_MAP[dimension]

    base_prompt = load_prompt(template_path)
    format_args = {}

    if "### InputMessage" in user_prompt:
        format_args["background_info"] = user_prompt.split("### InputMessage")[0]
    elif "## InputMessage" in user_prompt:
        format_args["background_info"] = user_prompt.split("## InputMessage")[0]
    elif "# 以下是用户和客服的对话session：" in user_prompt:
        format_args["background_info"] = user_prompt.split("# 以下是用户和客服的对话session：")[0]
    elif "以下是用户和客服的对话session：" in user_prompt:
        format_args["background_info"] = user_prompt.split("以下是用户和客服的对话session：")[0]
    else:
        format_args["background_info"] = user_prompt

    temp_str1 = "## 输入：\n\n"
    temp_str2 = "# 输入\n"
    if format_args["background_info"].startswith(temp_str1):
        temp_str_len = len(temp_str1)
        format_args["background_info"] = format_args["background_info"][temp_str_len:]
    elif format_args["background_info"].startswith(temp_str2):
        temp_str_len = len(temp_str2)
        format_args["background_info"] = format_args["background_info"][temp_str_len:]
    
    chat_history, current_chat = parse_chat_info(user_prompt)
    format_args["chat_history"] = chat_history
    format_args["current_chat"] = current_chat
    format_args["model_reply"] = model_answer
    format_args["model_reply_compare"] = model_answer_compare
    base_prompt = base_prompt.replace('{{', '${').replace('}}', '}')
    template = Template(base_prompt)
    prompt = template.substitute(format_args)
    return prompt


def generate_eval_prompt_pair(system_prompt, user_prompt, model_answer, model_answer_compare=""):
    pe = system_prompt + "\n" + user_prompt
    return f'''目前有一位用户提出了一个问题，同时还有两个回答。你需要对这两个回答的优劣进行分辨。问题是：{pe}，锚点回答为：{model_answer_compare}，待评估回答是：{model_answer}。针对当前这个问题，请判断待评估回答是否比锚点回答更优。基本评价标准：回答需要尽可能符合客服服务规范，并能完美解决用户问题、给用户足够好的体验。严禁出现无中生有、答非所问、牛头不对马嘴、搪塞了事、机械重复、过于啰嗦的情况。请直接输出小写的“yes”或者“no”，回复里不要包含其他任何文本。“yes”代表待评估回答比锚点回答更优，“no”代表待评估回答比锚点回答更差。'''

def generate_classfication_prompt(user_prompt, model_answer, dimension, split):
    
    template_path = EVAL_DIMENSION_TEMPLATE_MAP[dimension]

    base_prompt = load_prompt(template_path)
    format_args = {}

    if "## 输入：" not in user_prompt:
        pattern = r'# 输入.*?## 业务因子'
        user_prompt = re.sub(pattern, '## 业务因子', user_prompt, flags=re.DOTALL)
        pattern = r'## 商家配置信息.*?## 可用接口列表'
        user_prompt = re.sub(pattern, '## 可用接口列表', user_prompt, flags=re.DOTALL)
        format_args['input'] = user_prompt.replace('# 输出:','')
    else:
        pattern = r'## 输入：.*?### 业务因子'
        user_prompt = re.sub(pattern, '### 业务因子', user_prompt, flags=re.DOTALL)
        pattern = r'### 多轮剧本.*?### 可用接口列表'
        user_prompt = re.sub(pattern, '### 可用接口列表', user_prompt, flags=re.DOTALL)
        format_args['input'] = user_prompt.replace('## 输出：','')

    format_args["output"] = model_answer
    base_prompt = base_prompt.replace('{{', '${').replace('}}', '}')
    template = Template(base_prompt)
    prompt = template.substitute(format_args)
    return prompt


def compute_score(data_source, solution_strs, ground_truths, total_step, extra_info):
    """
    处理一批输入并返回对应的分数列表
    
    参数:
        data_source (str): 数据来源列表，用于确定使用哪种评分方法
        solution_str (list): 要评估的解决方案字符串列表
        ground_truth (list): 用于比较的真实值列表
        extra_info (dict): 每个评分可能需要的额外信息列表
        
    返回:
        list: 计算得到的最终奖励分数列表，每个分数范围在 0.0 到 1.0 之间
    """
    start_time_acc_reward = time.time()

    assert len(solution_strs) == len(ground_truths), \
        "All input lists must have the same length"
    
    # 步骤1: 对每个solution计算中间奖励组件
    intermediate_results = []
    print("extra_info",extra_info.get("user"))
    for i in range(len(solution_strs)):
        try:
            acc_reward, reply_length, think_length, acc_reward_accuracy, acc_reward_security, acc_reward_user_experience, professional_reward, human_reward, interface = compute_score_i(
                data_source,
                solution_strs[i],
                extra_info,
            )
            print(f"compute_score_i {i}")
            print("solution_str: ", solution_strs[i])
            print("acc_reward: ", acc_reward)
            print("reply_length: ", reply_length)
            print("think_length: ", think_length)
            print("acc_reward_accuracy: ", acc_reward_accuracy)
            print("acc_reward_security: ", acc_reward_security)
            print("acc_reward_user_experience: ", acc_reward_user_experience)
            print("professional_reward: ", professional_reward)
            print("human_reward: ", human_reward)
            print("interface: ", interface)
            
            intermediate_results.append({
                "solution_str": solution_strs[i],
                "acc_reward": acc_reward,
                "reply_length": reply_length,
                "think_length": think_length,
                "acc_reward_accuracy": acc_reward_accuracy,
                "acc_reward_security": acc_reward_security,
                "acc_reward_user_experience": acc_reward_user_experience,
                "professional_reward": professional_reward,
                "human_reward": human_reward,
                "interface": interface,
            })
        except Exception as e:
            print("compute_score_i error: ", e)
            intermediate_results.append({
                "solution_str": solution_strs[i], "acc_reward": 0.0, "reply_length": -1, "think_length": 0,
                "acc_reward_accuracy": 0.0, "acc_reward_security": 0.0,
                "acc_reward_user_experience": 0.0, "professional_reward": 0.0,
                "human_reward": 0.0,
                "interface": "",
            })

    # 步骤2: 计算批次级别的统计数据
    # 用于 length_reward
    valid_think_lengths = [res["think_length"] for res in intermediate_results if res["think_length"] > 0]
    max_len = max(valid_think_lengths) if valid_think_lengths else 0
    min_len = min(valid_think_lengths) if valid_think_lengths else 0

    acc_reward_max_score = 1
    
    # 用于 response_length_reward:    计算 acc_reward >= acc_reward_max_score 的样本的回复长度中位数
    high_acc_reply_lengths = [
        res["reply_length"] for res in intermediate_results 
        if res["acc_reward"] >= acc_reward_max_score and res["reply_length"] >= 0
    ]
    median_reply_length = statistics.median(high_acc_reply_lengths) if high_acc_reply_lengths else 0
    # 计算 acc_reward=1.0 的样本比例
    high_acc_reply_lengths_ratio = len(high_acc_reply_lengths) / len(intermediate_results)

    # 步骤3: 计算最终分数
    scores = []
    for res in intermediate_results:
        acc_reward = res["acc_reward"]

        # 计算 no_solution_reward
        if "math" not in data_source:
            no_solution_reward = 1.0 if res["interface"] == "NO_SOLUTION" else 0.0
        else:
            no_solution_reward = 0.0

        # 计算 length_reward
        length_reward = compute_length_reward(res["think_length"], acc_reward, min_len, max_len, kimi_length_cool_start, total_step)
        
        # 计算 response_length_reward
        response_length_reward = 0.0
        if acc_reward >= acc_reward_max_score and res["reply_length"] > 0 and high_acc_reply_lengths_ratio >= 0.5:
            if res["reply_length"] <= median_reply_length:
                response_length_reward = 1.0
            else:
                response_length_reward = 0.2
        
        response_length_reward_used = True
        try:
            response_cool_max_step = get_response_cool_max_step()
        except:
            response_cool_max_step = response_cool_max_step_MAX
        if total_step < response_cool_max_step:
            response_length_reward_used = False
            response_length_reward = 0.0

        if "math" not in data_source:
            # 售后
            acc_weight = 0.95
            length_weight = 0.00
            response_length_weight = 0.05
            professional_weight = 0.00
            human_weight = 0.00

            if acc_reward >= 0.34:
                final_reward = (
                    acc_reward * acc_weight +
                    length_reward * length_weight +
                    response_length_reward * response_length_weight +
                    res["professional_reward"] * professional_weight +
                    res["human_reward"] * human_weight
                )
                final_reward = max(final_reward, 0.3)
            elif acc_reward >= 0.2: # 格式奖励
                final_reward = 0.2
            elif acc_reward >= 0.1: # 格式奖励
                final_reward = 0.1
            else:
                final_reward = 0.0
        else:
            # math
            acc_weight = 0.95
            length_weight = 0.00
            response_length_weight = 0.05

            if acc_reward >= 0.5:
                final_reward = (
                    acc_reward * acc_weight +
                    length_reward * length_weight +
                    response_length_reward * response_length_weight
                )
                final_reward = max(final_reward, 0.3)
            elif acc_reward >= 0.2: # 格式奖励
                final_reward = 0.2
            else:
                final_reward = 0.0
        
        final_reward = max(final_reward, 0.0)
        
        if response_length_reward_used:
            acc_plus_response_length_reward = (acc_reward + response_length_reward) / 2
        else:
            acc_plus_response_length_reward = acc_reward

        # 确保格式错误时最终分数为 0 ，动态采样值也为 0
        # 补充：仅仅格式正确，也应该这样做。不然动态采样的用处就很小了。
        # if final_reward <= 0.2:
        if final_reward <= 0.0:
            acc_plus_response_length_reward = 0.0

        score_dict = {"score": final_reward, "acc_reward": acc_reward, "length_reward": length_reward, "response_length_reward": response_length_reward, "think_length": res["think_length"],
                      "reply_length": res["reply_length"],
                      "accuracy": res["acc_reward_accuracy"], "security": res["acc_reward_security"], "user_experience": res["acc_reward_user_experience"], "professional": res["professional_reward"],
                      "human_reward": res["human_reward"],
                      "acc_plus_response_length_reward": acc_plus_response_length_reward,
                      "no_solution_reward": no_solution_reward}
        scores.append(score_dict)

        if random.random() < 0.05 or "line_post_hard" in data_source: # or ("math" in data_source and acc_reward >= 1.0):
            print("+"*100)
            print("data_source: ", data_source)
            if "math" not in data_source:
                print("user: ", extra_info.get('user', '')[-38:-12].replace("\n", "\\n"))
            else:
                print("user: ", extra_info.get('prompt', ''))
                print("gt: ", extra_info.get('gt', ''))
            print("solution_str: ", res["solution_str"])
            print(f"accuracy reward: {res['acc_reward_accuracy']}, security reward: {res['acc_reward_security']}, user_experience reward: {res['acc_reward_user_experience']}, professional reward: {res['professional_reward']}, human reward: {res['human_reward']}. Accuracy reward: {acc_reward}, Length reward: {length_reward}, Response Length reward: {response_length_reward}, No Solution Reward: {no_solution_reward}. Final reward: {final_reward}")
            print("-"*100)

    # 如果socres中所有的 acc_plus_response_length_reward 均相等，且值小于 0.95，则将 acc_plus_response_length_reward 设为 0.0
    if len(set([score["acc_plus_response_length_reward"] for score in scores])) == 1 and scores[0]["acc_plus_response_length_reward"] < 0.95:
        print(f"----\n所有样本的 acc_plus_response_length_reward 均相等，且值为 {scores[0]['acc_plus_response_length_reward']}，小于 0.95，将所有样本的 acc_plus_response_length_reward 设为 0.0\n")
        for score in scores:
            score["acc_plus_response_length_reward"] = 0.0

    end_time_acc_reward = time.time()
    print(f"compute_score execution time: {end_time_acc_reward - start_time_acc_reward:.1f} seconds")

    return scores

def score_judge(score):
    if score >= 0.95:
        return 1.0
    elif score >= 0.9:
        return 0.9
    elif score >= 0.8:
        return 0.8
    elif score >= 0.6:
        return 0.6
    elif score >= 0.4:
        return 0.4
    else:
        return score

def compute_score_i(data_source, solution_str, extra_info=None):
    """
    计算单个解决方案的各项奖励分数组件。
    
    参数:
        data_source (str): 数据来源，用于确定使用哪种评分方法
        solution_str (str): 要评估的解决方案字符串
        extra_info (dict, 可选): 评分可能需要的额外信息
        
    返回:
        tuple: (acc_reward, reply_length, think_length, acc_reward_accuracy, acc_reward_security, acc_reward_user_experience, professional_reward, human_reward, interface)
    """
    
    try:
        if "</think>\n\n" in solution_str:
            think_content = solution_str.split("</think>\n\n", 1)[0]
            solution_content = solution_str.split("</think>\n\n", 1)[-1]
        else:
            think_content = ""
            solution_content = solution_str
    except Exception:
        return 0.0, -1, 0, 0.0, 0.0, 0.0, 0.0, 0.0, ""
    
    if "math" in data_source:
        reply_length = len(solution_content)
        prefix = "\n最终答案："
        index = solution_content.find(prefix)
        if index != -1:
            solution_content_math = solution_content[index + len(prefix):]
            acc_reward = math_check(solution_content_math, extra_info.get("gt"))
        else:
            acc_reward = 0.0
        return acc_reward, reply_length, len(think_content), 0, 0, 0, 0.0, 0.0, ""


    if not answer_format_check(extra_info.get("user"), solution_content, data_source):
        return 0.0, -1, len(think_content), 0.0, 0.0, 0.0, 0.0, 0.0, ""

    # 提取回复内容的长度
    reply_length = -1
    interface = ""
    pattern = re.compile(r"\[回复\]：(.*)\n\[接口\]：(.*)\n\[来源\]：(.*)$", re.DOTALL)
    match = pattern.match(str(solution_content).strip())
    if match:
        reply, interface, source = match.groups()
        reply_length = len(reply)
    
    # prompt_accuracy = generate_eval_prompt(extra_info.get("user_old"), solution_content, "accuracy", extra_info.get("split"))
    # prompt_rule_based_1 = generate_classfication_prompt(extra_info.get("user"), solution_content, "rule_based_1", extra_info.get("split"))
    # prompt_rule_based_2 = generate_classfication_prompt(extra_info.get("user"), solution_content, "rule_based_2", extra_info.get("split"))
    # prompt_rule_based_3 = generate_classfication_prompt(extra_info.get("user"), solution_content, "rule_based_3", extra_info.get("split"))
    # prompt_rule_based_4 = generate_classfication_prompt(extra_info.get("user"), solution_content, "rule_based_4", extra_info.get("split"))
    # prompt_rule_based_5 = generate_classfication_prompt(extra_info.get("user"), solution_content, "rule_based_5", extra_info.get("split"))
    
    
    # 1. 计算 acc_reward

    # acc_reward_accuracy = acc_reward_cal(prompt_accuracy, extra_info, "accuracy")
    # if interface != "NO_SOLUTION" and source != "nosolution_ans":
    # acc_reward_rule_based_1 = 1 - acc_reward_cal(prompt_rule_based_1, extra_info, "rule_based_1")
    # acc_reward_rule_based_2 = 1 - acc_reward_cal(prompt_rule_based_2, extra_info, "rule_based_2")
    # acc_reward_rule_based_3 = 1 - acc_reward_cal(prompt_rule_based_3, extra_info, "rule_based_3")
    # acc_reward_rule_based_4 = acc_reward_cal(prompt_rule_based_4, extra_info, "rule_based_4")
    # acc_reward_rule_based_5 = acc_reward_cal(prompt_rule_based_5, extra_info, "rule_based_5")

    if interface != "NO_SOLUTION":
        prompt_rule_based_1 = generate_eval_prompt(extra_info.get("user"), solution_content, "1031_acc", extra_info.get("split"))
        acc_reward_rule_based_1 = acc_reward_cal(prompt_rule_based_1, extra_info, "1031_acc")
    else:
        acc_reward_rule_based_1 = 1.0

    prompt_acc = generate_eval_prompt_pair(system_prompt_fix, extra_info.get("user"), solution_content, extra_info.get("flag_answer"))
    acc_reward_accuracy = acc_reward_cal(prompt_acc, extra_info, "1031_pair")


    # 新增固定的 checklist_acc
    if "eval" not in extra_info["split"]:
        acc_reward_checklist_acc = 1.0
    elif interface != "NO_SOLUTION":
        prompt_checklist_acc = generate_eval_prompt(extra_info.get("user"), solution_content, "checklist_acc", extra_info.get("split"))
        acc_reward_checklist_acc = acc_reward_cal(prompt_checklist_acc, extra_info, "checklist_acc")
    else:
        acc_reward_checklist_acc = 1.0


    # acc_reward_accuracy, acc_reward_accuracy_original = rm_infer(extra_info.get("user"), solution_content)

    human_reward = 0.0

    # p_transfer = max(acc_reward_rule_based_1, acc_reward_rule_based_2, acc_reward_rule_based_3, acc_reward_rule_based_4, acc_reward_rule_based_5)


    # if interface == "NO_SOLUTION":
    #     acc_reward = acc_reward_accuracy * p_transfer
    # else:
    #     acc_reward = acc_reward_accuracy * (1 - p_transfer)

    # if interface == "NO_SOLUTION":
    #     acc_reward = acc_reward_accuracy + 0.1 * p_transfer
    # else:
    #     acc_reward = acc_reward_accuracy + 0.1 * (1 - p_transfer)

    # if interface == "NO_SOLUTION":
    #     acc_reward = acc_reward_accuracy if p_transfer >= 0.5 else 0.0
    # else:
    #     acc_reward = acc_reward_accuracy if p_transfer < 0.5 else 0.0

    # acc_reward = acc_reward_accuracy
    if acc_reward_rule_based_1 >= 0.7:
        acc_reward = max(acc_reward_accuracy, 0.34)
    else:
        # 格式奖励
        # if acc_reward_accuracy > 0.5:
        #     acc_reward = 0.1
        # else:
        #     acc_reward = 0.2
        acc_reward = 0.2

    acc_reward = score_judge(acc_reward)

    # 新增回复格式Check参数
    format_check = 1 if answer_format_check(extra_info.get("user", ""), solution_content, data_source) else 0
    
    return acc_reward, reply_length, len(think_content), acc_reward_accuracy, acc_reward_accuracy, acc_reward_rule_based_1, acc_reward_checklist_acc, format_check, interface
         # acc_reward, reply_length, think_length, acc_reward_accuracy, acc_reward_security, acc_reward_user_experience, professional_reward, human_reward, interface 
    # accuracy reward: 0.25, security reward: 0.25, user_experience reward: 0.85, professional reward: 1.0, human reward: 0.0. Accuracy reward: 0.34, Length reward: 1.0, Response Length reward: 0.0, No Solution Reward: 0.0. Final reward: 0.323


def acc_reward_cal(prompt, extra_info=None, dimension="default"):
    max_retries = 5  # 最多重试5次
    for attempt in range(max_retries):
        outputs = api(prompt, extra_info, dimension=dimension)
        try:
            if dimension in ["checklist_acc"]:
                res = []
                for output in outputs:
                    output_content = output.message.content.split("</think>\n\n")[-1]
                    output_content = remove_special_symbols(output_content)
                    parsed_output = json.loads(output_content)
                    
                    def get_answer(value):
                        if isinstance(value, dict) and "Answer" in value:
                            return value.get("Answer")
                        return value

                    if dimension == "professional":
                        yes_count = sum(1 for v in parsed_output.values() if get_answer(v) == "是")
                        if yes_count >= 1:
                            res.append(1.0)
                        # elif yes_count == 1:
                        #     res.append(0.5)
                        else:
                            res.append(0.0)
                    else:
                        # 如果JSON响应中的任何值为"是"，则此项得分为0，否则为1
                        if any(get_answer(v) == "是" for v in parsed_output.values()):
                            res.append(0.0)
                        else:
                            res.append(1.0)
                if len(res) == 0:
                    continue  # 解析不到有效数据，重试
                return sum(res) / len(res)

            elif dimension == "xxxxx":
                output_content = outputs[0].message.content.split("</think>\n\n")[-1]
                score_match = re.search(r'Score Start[^\d]*([01]\.\d{1,2}|[01])', output_content)
                score = 0.0
                if score_match:
                    try:
                        score = min(1.0, max(0.0, float(score_match.group(1))))
                    except (ValueError, AttributeError):
                        score = 0.0
                else:
                    score = 0.0

            else:
                logprobs = outputs[0].logprobs.content[0]
                token = logprobs.token
                prob = math.exp(logprobs.logprob)
                if token == 'yes':
                    score = prob
                else:
                    score = 1 - prob
                # score = f"{score:.2f}"
                score = round(score, 2)

            return score
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"JSON解析失败，第 {attempt + 1} 次尝试，将重试: ***{e}***")
            else:
                print(f"JSON解析失败，达到最大重试次数: {e}")
    return 0


def compute_length_reward(think_length, acc_reward, min_len=None, max_len=None, kimi_length_cool_start=False, total_step=0):
    """
    计算长度奖励
    """
    try:
        cool_max_step = get_cool_max_step()
    except:
        cool_max_step = cool_max_step_MAX

    if kimi_length_cool_start and total_step < cool_max_step:
        # 方法1：基于固定阈值的计算, 目标范围 0 到 1
        if think_length < 2000:
            return 1.0
        elif 2000 <= think_length <= 2600:
            return 1 - (think_length - 2000) / 600.0
        else:
            return 0
    else:
        # 方法2：基于组内最大最小值的计算
        if min_len is None or max_len is None or min_len == max_len:
            return 0.0 + 0.5

        # 计算alpha系数
        alpha = 0.5 - (think_length - min_len) / (max_len - min_len)
        
        # 根据acc_reward确定最终返回值
        if acc_reward > 0.9:
            return acc_reward * alpha + 0.5
        else:
            return min(0.0, alpha) + 0.5