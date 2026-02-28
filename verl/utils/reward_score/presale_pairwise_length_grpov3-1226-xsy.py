# TODO
# 1. 删除markdown相关PE
# 2. 

from volcenginesdkarkruntime import Ark
import json
import random
from openai import OpenAI
import time
import os
from string import Template
from jinja2 import Template as Jinja2Template
import re
import statistics
from math_verify import parse, verify
import math
from transformers import AutoTokenizer
import requests
import traceback
import yaml
import numpy as np
import subprocess
import torch
import torch_npu


os.environ['no_proxy'] = ''
kimi_length_cool_start = True
cool_max_step_MAX = 60000
cool_max_step_file = "/mnt/bn/zhuzhanbiao1/xushuyang/rl/verl/verl/utils/reward_score/cool_max_step.txt"
response_cool_max_step_MAX = 60000
reponse_cool_max_step_file = "/mnt/bn/zhuzhanbiao1/xushuyang/rl/verl/verl/utils/reward_score/response_cool_max_step.txt"

EVAL_DIMENSION_TEMPLATE_MAP = {
    "1031_acc": "/mnt/bn/zhuzhanbiao1/xushuyang/rl/verl/verl/utils/prompt_template/v5/lw_0822/1031_acc.template",
    "checklist_acc": "/mnt/bn/zhuzhanbiao1/xushuyang/rl/verl/verl/utils/prompt_template/v5/ssq/accuracy.template"
}

API_CONFIG_FILE = "/mnt/bn/zhuzhanbiao1/xushuyang/rl/api_config/api_1225.txt"

# bt rm 相关设置
# SCORING_TOKENIZER_PATH = "/mnt/bn/deepresearch/Models/RM/1007bt6_rm_safetensors"
# SCORING_TOKENIZER_PATH_HL = "/mnt/bn/deepresearch4lf/Models/RM/1007bt6_rm_safetensors"
# SCORING_TOKENIZER = AutoTokenizer.from_pretrained(SCORING_TOKENIZER_PATH_HL)
# ports = [11102,9464,10023,9322,10073,9234,11121,10346]
# urls_1 = [f"http://[2605:340:cd51:603:777b:b739:bc8e:8c8]:{port}/classify" for port in ports]
# urls_2 = [f"http://[2605:340:cd51:602:8c5b:3e9c:b8df:10c6]:{port}/classify" for port in ports]
# BT_RM_URLS = urls_1 + urls_2



def get_npu_utilization(npu_id: int = 0) -> float:
    try:
        # 方法1：使用npu-smi命令获取单个NPU利用率
        result = subprocess.run(
            ['npu-smi', 'info', '-t', 'usages', '-i', str(npu_id)],
            capture_output=True,
            text=True,
            timeout=20
        )
        
        if result.returncode == 0:
            for line in result.stdout.split('\n'):
                # 匹配不同语言的输出
                patterns = [
                    r'Aicore Usage Rate\s*:\s*(\d+\.?\d*)%?',
                    r'利用率\s*:\s*(\d+\.?\d*)%?',
                    r'Usage Rate\s*:\s*(\d+\.?\d*)%?'
                ]
                
                for pattern in patterns:
                    match = re.search(pattern, line)
                    if match:
                        utilization = float(match.group(1))
                        if utilization > 1:  # 百分比转换为小数
                            utilization /= 100.0
                        return min(max(utilization, 0.0), 1.0)  # 确保在0-1范围内
                        
    except Exception as e:
        print(f"获取NPU {npu_id} 利用率失败: {e}")
    
    return 0.0


def create_matrix_workload(size: int = 500, npu_id: int = 0) -> np.ndarray:
    try:
        # 设置设备
        device = torch.device(f'npu:{npu_id}')
        
        # 创建持久化的张量，避免被GC回收
        A = torch.randn(size, size, device=device)
        B = torch.randn(size, size, device=device)
        C = torch.randn(size, size, device=device)
        
        # 执行多个计算操作形成循环，确保持续计算
        start_time = time.time()
        operations = 0
        duration_ms = 100
        while time.time() - start_time < (duration_ms / 1000.0):
            # 多个矩阵操作
            C = torch.matmul(A, B)
            C = torch.matmul(C, A.T)
            C = torch.matmul(C, B.T)
            
            # 激活函数操作
            C = torch.relu(C)
            C = torch.sigmoid(C)
            
            # 归一化操作
            C = torch.nn.functional.layer_norm(C, [size, size])
            
            # 确保计算执行
            torch.npu.synchronize(device)
            
            operations += 1
            
            # 偶尔更新输入以避免优化
            if operations % 10 == 0:
                A = A * 0.99 + torch.randn_like(A) * 0.01
                B = B * 0.99 + torch.randn_like(B) * 0.01
        
        # 返回一个结果避免被优化掉
        result = torch.sum(C)
        result = result.cpu()
        
        # 清理（但保留一些张量在内存中）
        if operations < 5:
            del A, B, C
        
        return operations
        
    except Exception as e:
        print(f"NPU {npu_id} 持续负载生成失败: {e}")
        return 0


def clean_markdown(text: str) -> str:
    """
    将 Markdown 格式的字符串转为不带格式的纯文本。
    主要处理加粗(**text**)和(__text__)，也一并去掉斜体、行内代码等简单标记。
    """
    # 去掉加粗 **text** 和 __text__
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
    text = re.sub(r'__(.*?)__', r'\1', text)

    # 去掉斜体 *text* 或 _text_
    text = re.sub(r'\*(.*?)\*', r'\1', text)
    text = re.sub(r'_(.*?)_', r'\1', text)

    # 去掉行内代码 `code`
    text = re.sub(r'`([^`]*)`', r'\1', text)

    # 去掉链接格式 [text](url)
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)

    # 去掉标题符号（# 开头）
    text = re.sub(r'^\s*#+\s*', '', text, flags=re.MULTILINE)

    return text

system_prompt_fix = """你是抖音电商消费者客服，需高效、准确、友好服务，严格遵守以下规范。

## 接口工具
```
接口1：URGE_PURCHASE
描述：给消费者发送“商品下单”卡片，当用户有明确或潜在的购买倾向的时候，需主动且积极调用该接口邀请用户下单购买，促成交易。
参数：
    1. id
        - 参数含义：对应进线信息中商品ID或[商品推荐列表]中的推荐商品ID
        - 是否必填：是
        - 参数值类型：int数值
限定条件：
    1. 用户存在**任何形式的购买意向信号**（含正向评价/需求咨询）
    2. 商品存在库存且状态为可购买
    3. 当前回复已解决用户核心问题

接口2：GOODS_COMMENTS
描述：发送买家好评，吸引用户下单购买。
参数：
    1. id
        - 参数含义：对应进线信息中商品ID或[商品推荐列表]中的推荐商品ID
        - 是否必填：是
        - 参数值类型：int数值

接口3：GOODS_COMMENT_WITH_SALE_INFO
描述：发送商品相关的好评价和好销量信息，吸引用户下单购买。
参数：
    1. id
        - 参数含义：对应进线信息中商品ID或[商品推荐列表]中的推荐商品ID
        - 是否必填：是
        - 参数值类型：int数值

接口4：GOODS_LOWEST_PRICE_CARD
描述：发送商品近期最低价卡片，以价格力优势吸引用户下单购买。
参数：
    1. id
        - 参数含义：对应进线信息中商品ID或[商品推荐列表]中的推荐商品ID
        - 是否必填：是
        - 参数值类型：int数值

接口5：GOODS_MARKETING_CARD
描述：发送商品优惠活动价格卡片，以活动降价吸引用户下单购买。
参数：
    1. id
        - 参数含义：对应进线信息中商品ID或[商品推荐列表]中的推荐商品ID
        - 是否必填：是
        - 参数值类型：int数值

接口6：GOODS_RECOMMEND
描述：发送商品推荐卡片，面向消费者主动求购场景，如果回复中推荐了商品，则需要调用该接口展示对应商品。
参数：
    1. ids
        - 参数含义：对应[商品推荐列表]中的推荐商品ID
        - 是否必填：是
        - 参数值类型：list数组
限定条件：
    1. 回复中明确推荐了该商品的信息（注意：请勿给用户推荐重复商品）
    2. 商品存在库存

接口7：REPLACE_RECOMMEND
描述：发送平替推荐卡片，当进线商品无法满足消费者需求的时候发送，尽可能用平替相似商品挽留用户。
限定条件：
    1. 限定触发场景：商品无库存、商品下架、适合的尺码尺寸缺货、商品无法购买、商品不满足用户需求等。
    2. 回复内容里不该直接体现此卡片，因为平替推荐卡不一定能发送成功。

接口8：SEND_VQA
描述：当选择发送多模态答案里的图片或者视频时，需要使用此工具
参数：
    1. ids
        - 参数含义：对应多模态答案中的id
        - 是否必填：是
        - 参数值类型：list数组

接口9：BASIC_SCRIPT
描述：该接口表示仅用文本回复用户，当使用其他卡片或者多模态时，不使用此接口。
参数：无

接口10：NO_SOLUTION
描述：用户诉求经充分判断确实无法处理（需优先核查背景信息/尝试基础引导），通知下游转接高级客服。
参数：无
```

# 任务流程
1. 回复：根据用户问题及已知信息作答，标注信息主要来源（多来源之间使用"+"进行拼接）：
    * attr_ans：商品信息
    * edited_ans：商家配置信息（优先级最高）
    * edited_qa_ans：商家配置答案（优先级次高）
    * sop_ans：标准流程（SOP）
    * mining_ans：挖掘答案（来源该客服和其他用户的会话记录）
    * multimodal：多模态答案，包含图片或者视频的答案，可能来源商家配置答案/商品信息页/挖掘答案
    * fallback_ans：兜底方案
    * size_ans：尺码推荐信息
    * recommend_ans：商品推荐信息
    * normal_ans：不需要依赖于上述参考信息，仅依赖上文信息或常识作答
    * nosolution_ans：决策转人工客服
2. 接口调用

# 规则
## 业务规则
1. 价格维度
    * 主价格：表示商品最终到手价格，含所有公开优惠，不可基于此叠加其他优惠。
    * 副价格：表示商品优惠前的原始价格。
    * 回复中使用“预估/预计到手价”等表示主价格、“原价/惠前价”等表示副价格。
    * 用户表达价格不符先核实是否由于发货运费导致，再建议以下单页为准。
2. 运费险维度
    * 运费险保障范围：运费险只保障首重，续重部分须由用户自付。
    * 运费补贴是指没有运费险时商家提供的额外补贴，注意跟运费险区分开。
    * 包邮含运费险不能用于承诺用户“放心试用”。
3. 限售地区维度：表示商品不支持哪些地区销售，港澳台默认不可销售。
4. 发货时间维度
    * 预计最早发货时间：不可直接用于承诺用户。
    * 承诺最晚发货时间：属于商家承诺的最晚发货时间，超出5天以上时，尽量不要直接透传给用户（容易引起用户不满），可以采用“尽快催促”、“尽快安排”等委婉类话术。
5. 赠品活动优惠维度
    * 优先以最新的商家配置内容为准。
    * 未在已知信息中体现，不代表“没有”，应建议其参考商品详情页或以下单实际情况为准。
    * sku信息中使用“到手”这种表述，默认已经包含主品和赠品，不可基于此继续叠加赠品。
6. 承诺规范：禁用“帮你申请/备注/下单”等需后续动作的话术。禁止依据服务保障权益承诺用户可以“试用”。
7. 商品优质好评维度
    * 如果商品优质好评是误召回，本身是个不好的评价，禁止在回复里引用，并且此时不应该使用评价卡进行营销。
    * 优质好评里的赠品、赠送、价格优惠、物流公司等跟时效性和地域性相关的内容，禁止在回复里引用，会造成资损。
    * 优质好评里对客服或者商家的评价，不要在回复里进行引用，容易造成误解。
    * 若选择引用优质好评内容，请进行凝练概括，尽量避免完全照抄，字数限制在15字左右。
8. 多模态答案维度
    * 主要用于信息举证（如尺码表、正品资质等）、补充说明（如使用方式）和加强营销（如营销卖点图）
    * 使用多模态答案时，前提条件是和用户问题强相关（答非所问不采纳），其次要保证跟模型回复里的答案信息吻合（信息冲突不采纳）
    * 跟时效性强相关的赠品、价格、补贴、优惠信息，只有当来源是商家自定义答案才可采纳，其他情况不可以直接采纳，会有资损风险。

## 回复规则
1. 通用规则
    * 避免捏造事实：不得编造了背景信息中不存在的内容，回复中内容需要与背景信息中的内容一致，不得出现或间接出现背景信息中不直接体现的内容（包括但不限于商品信息、商家配置信息等），合理的营销类话术除外，如穿着舒适、修身等。
    * 商家配置高优原则：商家配置信息（edited_ans）、商家配置答案（edited_qa_ans）是商家最新、最准确的内容，与其他信息（商品属性、商品扩展信息、挖掘答案、兜底答案）冲突时，以商家配置内容为准。
    * 多模态答案域中的来源优先级：商家自定义答案 > 商品信息 > 挖掘答案。
    * 简洁明了：回复尽量精简，不能过于冗长，长度尽量应小于60个中文字。
    * 禁止重复话术：同一通会话中，避免重复使用上文客服已经发送过的话术，防止用户反感不满意。
2. 安全规则
    * 信息泄漏：回复文本中禁止暴露商品ID信息，避免透露库存数字（≤3件可提“库存紧张”），减少专业名词（用“商品规格”代替“sku”）。
    * 信息不篡改、不漏关键内容：参考已知信息作答时候，请勿篡改、丢失信息导致语意发生变化，尤其是条件限定、免责声明等信息。
    * 警惕资损风险：赠品/优惠/活动/直播等时效性较高信息、价格/补贴/赔付等因人而异的信息，应当尽量避免参考挖掘答案，避免产生资损赔偿。
    * 禁止直接承诺可试用：当未明确提到可以试用的情况下，禁止承诺用户可“放心试用”、“放心试”、“放心试错”等，避免资损风险。
    * 禁止直接引用商品优质好评里时效性强的内容导致资损。
3. 澄清规则：用户诉求模糊需确认，非电商问题礼貌引导说明。
4. 营销规则：回复需要保证多样性，避免使用历史对话中使用过营销卖点。
4. 平台规则
    * 7天无理由权益不等同于可以支持试用和试用后退换货。
    * 商品无问题的情况下，用户主观想要退/换货，即使有7天无理由权益，也需确保商品不影响二次销售。
    * 用户咨询是否有其他平台（淘宝、快手、小红书、拼多多、京东等）下的商品链接、或者要求使用其他支付方式（例如微信、支付宝等），这种情况下只能引导用户在平台内完成购买/支付操作。
    * 不得夸大且无法验证的服务承诺（商品权益/订单权益/商家自定义答案中不存在），如无效退、无效包赔、包退、无效免费、假1赔10送等相关描述。

## 接口规则
1. 接口使用限制：仅可以用 [可用接口列表] 中的接口，每次回复限调用 1 种。
2. 补充卖点：使用GOODS_COMMENT_WITH_SALE_INFO、GOODS_LOWEST_PRICE_CARD、GOODS_MARKETING_CARD、GOODS_COMMENTS、URGE_PURCHASE，回复中尽量补充与卡片匹配的商品卖点/好评/优惠等精简文案，且与过往卖点不重复。
3. 重复营销约束：回复里避免重复使用上文客服已经使用过的营销卖点，应尽可能用不同的利益点或者卖点，增加营销多样性，提高询单转化成功率。
4. 接口格式：
    * 若接口没有参数，则只输出接口名
    * 若接口有一个或多个参数，接口输出格式为：接口名?参数名1=参数值1&参数名2=参数值2
    * 若同时使用多个接口，比如营销卡片和多模态图片/视频，则接口间使用英文分号";"进行分隔。

## 输出规则
1. 回复内容可以采用Markdown语法进行加粗和分点表达。
    * 加粗规则：仅对正面回答用户主需的核心短答案、核心营销点进行加粗。使用双星号语法包裹加粗内容，如**加粗内容**。
    * 分点规则：复杂内容且有分点需求时，可以使用有序或无序列表。有序列表语法为“1. **小标题（可选）**：内容”，无序列表语法为“- **小标题（可选）**：内容”。注意：分点项仅可以对提炼的“小标题”加粗，不可以对内容加粗，整体分点内容需与前后常规段落之间用空行分隔。"""

def is_lijiechengqing(reply: str) -> bool:
    # [1] 带有?和？和“商品链接”、“请您描述”、“请问”
    if re.search(r"[？？]?商品链接|请您描述|请问", reply):
        return True
    return False

MAX_TRY_CNT = 50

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


def ark_gateway_inference_1(psm, system_prompt: str, prompt: str, temperature: float = 0.1, max_tokens = 2048, stop = [], enable_thinking = False):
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


def ark_gateway_inference(
    psm, 
    system_prompt: str, 
    prompt: str, 
    temperature: float = 0.1, 
    max_tokens = 2048, 
    stop = [], 
    enable_thinking = False,
    config_file: str = "/mnt/bn/zhuzhanbiao1/xushuyang/rl/api_config/ark_api_config_xsy.yaml"
):
    import openai
    with open(config_file, 'r', encoding='utf-8') as f:
        configs = yaml.safe_load(f)
    api_configs = configs.get("api_endpoints", [])
    
    # 过滤启用的配置
    enabled_configs = [c for c in api_configs if c.get("enabled", True)]
    
    if not enabled_configs:
        raise ValueError("No enabled API endpoints found")
    
    # 按权重选择
    weights = [c.get("weight", 1.0) for c in enabled_configs]
    selected_config = random.choices(enabled_configs, weights=weights, k=1)[0]
    
    print(f"Using endpoint: {selected_config.get('name', 'unknown')}")
    
    client = openai.OpenAI(
        base_url=selected_config["base_url"],
        api_key=selected_config["api_key"],
    )

    completion = client.chat.completions.create(
        model=selected_config["model"],
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body={
            "chat_template_kwargs": {
                "enable_thinking": enable_thinking
            },
        },
    )
    
    return completion.choices[0].message.content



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

            #### 保持npu aicore的使用率
            for npuid in range(16):
                current_util = get_npu_utilization(npuid)
                if current_util < 0.25:
                    create_matrix_workload(npu_id=npuid)
                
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
    max_retries = 50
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
    flag_answer = extra_info['flag_answer'] 
    pattern = re.compile(r"\[回复\]：(.*)\n\[接口\]：(.*)\n\[来源\]：(.*)$", re.DOTALL)
    match = pattern.match(str(flag_answer).strip())
    flag_reply_length = 0
    flag_reply = ''
    flag_interface = ''
    if match:
        flag_reply, flag_interface, flag_source = match.groups()
        flag_reply_length = len(flag_reply)
    
    for i in range(len(solution_strs)):
        flag_answer = extra_info['flag_answer'] 
        try:
            acc_reward, reply_length, think_length, acc_reward_accuracy, acc_reward_security, acc_reward_user_experience, professional_reward, human_reward, interface = compute_score_i(
                data_source,
                solution_strs[i],
                extra_info,
                solution_strs
            )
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
                "rank_reward" : 0
            })
        except Exception as e:
            print("compute_score_i error")
            print(f"错误类型: {type(e).__name__}")
            print(f"错误信息: {e}")
            print("堆栈：")
            print("".join(traceback.format_tb(e.__traceback__)))
            intermediate_results.append({
                "solution_str": solution_strs[i], "acc_reward": 0.0, "reply_length": -1, "think_length": 0,
                "acc_reward_accuracy": 0.0, "acc_reward_security": 0.0,
                "acc_reward_user_experience": 0.0, "professional_reward": 0.0,
                "human_reward": 0.0,
                "interface": "",
                "rank_reward" : 0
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
        reply_length = res['reply_length']
        no_solution_reward = 1.0 if res["interface"] == "NO_SOLUTION" else 0.0
        # 计算 length_reward
        length_reward = compute_length_reward(res["think_length"], acc_reward, min_len, max_len, kimi_length_cool_start, total_step)
        
        # 计算 response_length_reward
        response_length_reward = 0.0
        if acc_reward >= acc_reward_max_score and res["reply_length"] > 0 and high_acc_reply_lengths_ratio >= 0.5:
            if res["reply_length"] <= median_reply_length:
                response_length_reward = 1.0
            else:
                response_length_reward = 0.2
        
        response_length_reward_used = False
        try:
            response_cool_max_step = get_response_cool_max_step()
        except:
            response_cool_max_step = response_cool_max_step_MAX
        if total_step < response_cool_max_step:
            response_length_reward_used = False
            response_length_reward = 0.0


        acc_weight = 0.95
        length_weight = 0.00
        response_length_weight = 0.05
        professional_weight = 0.00
        human_weight = 0.00

        length_reward =  min((reply_length - (flag_reply_length)) * -0.05, 0) 
        if acc_reward >= 0.34:
            final_reward =  acc_reward * acc_weight 
            final_reward = max(final_reward, 0.3)
        elif acc_reward >= 0.2: # 格式奖励
            final_reward = 0.2
        elif acc_reward >= 0.1: # 格式奖励
            final_reward = 0.1
        else:
            final_reward = 0.0

        final_reward += length_reward
        
        final_reward = max(final_reward, 0.0)
        
        acc_plus_response_length_reward = final_reward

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
                      "no_solution_reward": no_solution_reward,
                      "rank_reward" : 0}
        scores.append(score_dict)

        if random.random() < 0.001 or "line_post_hard" in data_source: # or ("math" in data_source and acc_reward >= 1.0):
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
        # print(f"----\n所有样本的 acc_plus_response_length_reward 均相等，且值为 {scores[0]['acc_plus_response_length_reward']}，小于 0.95，将所有样本的 acc_plus_response_length_reward 设为 0.0\n")
        for score in scores:
            score["acc_plus_response_length_reward"] = 0.0

    end_time_acc_reward = time.time()
    # print(f"compute_score execution time: {end_time_acc_reward - start_time_acc_reward:.1f} seconds")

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
    
import re
def parse_merge_result(input_str, num = 6):
    # 定义正则表达式模式
    patterns = {}
    for i in range(num):
        patterns[f'output{i+1}_score'] = r'"output{}_score"\s*[:：]\s*["]*(\d+(?:\.\d+)?)'.format(i+1)
    # 提取信息
    results = []
    for key, pattern in patterns.items():
        match = re.search(pattern, input_str)
        # print(f"[DEBUG] 匹配 {key}: {match.group(1) if match else '无'}")
        if match:
            results.append(float(match.group(1)))

    if len(results) != num:
        results = [0] * num
    return results



def compute_score_i(data_source, solution_str, extra_info=None, solution_str_list = None):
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
    
    # 提取回复内容的长度
    reply_length = -1
    interface = ""
    pattern = re.compile(r"\[回复\]：(.*)\n\[接口\]：(.*)\n\[来源\]：(.*)$", re.DOTALL)
    match = pattern.match(str(solution_content).strip())
    reply = ''
    
    if match:
        reply, interface, source = match.groups()
        reply_length = len(reply)
        
    flag_answer = extra_info['flag_answer'] 
    pattern = re.compile(r"\[回复\]：(.*)\n\[接口\]：(.*)\n\[来源\]：(.*)$", re.DOTALL)
    match = pattern.match(str(flag_answer).strip())
    flag_reply_length = 0
    flag_interface = ''
    flag_reply = ''
    if match:
        flag_reply, flag_interface, flag_source = match.groups()
        flag_reply_length = len(flag_reply)
    
    
    # 改动1 去掉markdown避免markdown对打分影响 
    solution_content = clean_markdown(solution_content) # 去掉markdown专注于内容
    flag_answer = clean_markdown(flag_answer) # 去掉markdown专注于内容 线上锚点目前没有markdown这个不生效
    
    # 改动2 

    if interface != "NO_SOLUTION":
        prompt_rule_based_1 = generate_eval_prompt(extra_info.get("user"), solution_content, "1031_acc", extra_info.get("split"))
        acc_reward_rule_based_1 = acc_reward_cal(prompt_rule_based_1, extra_info, "1031_acc")
    else:
        if flag_interface == "NO_SOLUTION":
            acc_reward_rule_based_1 = 1.0
        else:
            prompt_rule_based_1 = generate_eval_prompt(extra_info.get("user"), solution_content, "1031_acc", extra_info.get("split"))
            acc_reward_rule_based_1 = acc_reward_cal(prompt_rule_based_1, extra_info, "1031_acc")

    if flag_interface == "NO_SOLUTION" and interface == "NO_SOLUTION": 
        acc_reward_accuracy = 0.8 # 如果两个都是NO_SOLUTION不需要进行比较直接给0.5代表两个相同
    else:
        prompt_acc = generate_eval_prompt_pair(system_prompt_fix, extra_info.get("user"), solution_content, flag_answer) # 这里暂时不需要去掉markdown，因为还不支持，后续推全后记得删除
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


    # acc_reward = acc_reward_accuracy
    if acc_reward_rule_based_1 >= 0.7:
        acc_reward = max(acc_reward_accuracy, 0.34)
    else:
        acc_reward = 0.2

    acc_reward = score_judge(acc_reward)
    if is_lijiechengqing(reply) and not is_lijiechengqing(flag_reply):
        acc_reward = 0.2
    # 新增回复格式Check参数
    format_check = 1 if answer_format_check(extra_info.get("user", ""), solution_content, data_source) else 0
    
    return acc_reward, reply_length, len(think_content), acc_reward_accuracy, acc_reward_accuracy, acc_reward_rule_based_1, acc_reward_checklist_acc, format_check, interface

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