from pprint import pprint
def split_conversation(text):
    # 定义角色关键字
    roles = ["客服", "系统", "用户"]

    # 初始状态
    current_role = None
    buffer = []
    results = []

    # 按行处理
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue

        matched_role = None
        for r in roles:
            if line.startswith(r + "："):
                matched_role = r
                content = line[len(r) + 1:]  # 去掉 "角色："
                break

        if matched_role:
            # 如果切换了角色，先保存之前的记录
            if current_role is not None:
                results.append({
                    "role": current_role,
                    "content": "\n".join(buffer)
                })
                buffer.clear()

            current_role = matched_role
            buffer.append(content)
        else:
            # 没有匹配到角色，则认为是上一行角色的续行
            buffer.append(line)

    # 保存最后一段
    if current_role is not None:
        results.append({
            "role": current_role,
            "content": "\n".join(buffer)
        })

    return results

def filter_kefu(results):
    """只保留客服的对话"""
    return [item["content"] for item in results if item["role"] == "客服" and '发送了一张' not in item['content']]  

def parse_chat_info(input_text):
    """
    解析聊天信息，获取 chat_history 和 current_chat。
    :param input_text: 输入的原始文本
    :return: chat_history, current_chat
    """
    if not isinstance(input_text, str):
        return "", ""
    # 检查两种分隔符
    if "### InputMessage" in input_text:
        parts = input_text.split("### InputMessage", 1)
    elif "# 以下是用户和客服的对话session：" in input_text:
        parts = input_text.split("# 以下是用户和客服的对话session：", 1)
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

    # 按行分割并查找最后一个以"用户"开头的行
    lines = code_block.rstrip().split('\n')
    last_user_line_index = -1
    for i in reversed(range(len(lines))):
        if lines[i].startswith("用户"):
            last_user_line_index = i
            break

    if last_user_line_index != -1:
        chat_history = '\n'.join(lines[:last_user_line_index]).strip()
        current_chat = '\n'.join(lines[last_user_line_index:]).strip()
    else:
        chat_history = code_block.strip()
        current_chat = ""
    
    return chat_history, current_chat


def get_split_vars(input_text):
    format_args  = {}
    assert "# 以下是用户和客服的对话session" in input_text
    format_args["background_info"] = input_text.split("# 以下是用户和客服的对话session：")[0]
    chat_history, current_chat = parse_chat_info(input_text)
    format_args["chat_history"] = chat_history
    format_args["current_chat"] = current_chat
    return format_args
    
if __name__ == "__main__":
    sample_text = """# 系统信息
- 当前时间：2025/08/16 13:37:51

# 店铺信息
- 店铺名称：MOTONOZEN素之然官方旗舰店
- 是否抖音旗舰店：是

# 用户信息
- 用户在该店铺的会员状态：不是会员

# 进线商品信息
## 商品信息
商品ID：0

- 商品基础信息：商品名称：素之然经典双眼皮贴女自然隐形防水防汗肤色轻薄服帖无痕蕾丝网状 商品属性：保质期:5年,使用方法:贴在眼皮上,是否临期:否,适合肤质:所有肤质,品牌:MOTONOZEN/素之然,产地:中国大陆,类型:蕾丝,颜色分类:肤色,条形码:4580521700017,产品名称:双眼皮贴,包装类型:普通装,生产企业名称:三创株式会社, 
- 商品扩展信息：{"商品词": ",化妆棉,湿巾,粉底,卸妆,卸妆水,睫毛,双眼皮贴,眼影", "样式": "单面款,单面,V型端", "通用卖点": "型号多样,6种型号,双面款,正品,舒适,防伪码,眼型各异", "款型/版本": "经典款,透明款", "商品": "双眼皮贴", "产品功能": "取贴,告别单眼皮,按压贴合,轻薄", "痛点": "单眼皮", "码数/尺寸": "W16*H2mm", "货号": "731201951317"}
- 类目：一级类目：彩妆/香水/美妆工具；二级类目：美妆工具；三级类目：双眼皮贴；
- 是否大件商品：否
- 是否虚拟商品：否
- 是否是预售商品：否

- sku信息：[尺码：【一包无赠品】双面M（加深双眼皮） ]（库存：47176，主价格：19.80元，副价格：29.80元）
[尺码：【一包无赠品】双面L（适合多层眼皮） ]（库存：45709，主价格：19.80元，副价格：29.80元）
[尺码：【一包无赠品】单面S（调整眼头眼尾） ]（库存：43859，主价格：19.80元，副价格：29.80元）
[尺码：【一包无赠品】单面M（适合小内双单眼皮 调整眼皮宽度） ]（库存：32573，主价格：19.80元，副价格：29.80元）
[尺码：【一包无赠品】单面L（适合内双肿眼泡） ]（库存：42154，主价格：19.80元，副价格：29.80元）
[尺码：【一包无赠品】双面S（局部调整） ]（库存：45966，主价格：19.80元，副价格：29.80元）

- 商品状态：可购买
- 商品购买数量上限：5
- 商品限售地区：限售地区:台湾省 澳门特别行政区 香港特别行政区 

- 预计最早发货时效：5小时内
- 承诺最晚发货时效：48小时以内
- 预计发货地址：浙江省 金华市
- 发货运费：包邮

- 商品是否有运费险：是
- 商品服务保障权益：运费险 7天无理由退货 极速退款 晚发即赔 

- 优惠活动：（平台券-满20减10,）
- 是否支持国补：否

- 商品卖点：（好评6万,超十万人买过,超6千人回购,）
- 价格卖点：（同款好价,）

## 商家配置信息
```

```

## 商家配置答案
```

```

## 标准流程（SOP）
```

``` 

## 挖掘答案
```
挖掘答案1:
用户：m、l怎么选
客服：宝子，单面S 适合本身有双眼皮，可以用它进行修饰调整哟；单面M 适合小双、加大双眼皮宽度、单眼皮等者使用，是大众首选通用型哟；单面L 适合内双、纯单眼皮等者使用，贴出较大的双眼皮，达到网红深邃效果，适合上镜拍照哟；
挖掘答案2:
用户：m、l怎么选
客服：宝，如果您不介意可以拍一张您眼型的照片，这边帮您推荐适合的型号。单面S适合本身有双眼皮，可用于修饰调整；单面M适合小双、加大双眼皮宽度、单眼皮等，是大众首选通用型；单面L适合内双、纯单眼皮等，能贴出较大双眼皮，达到网红深邃效果，适合上镜拍照
挖掘答案3:
用户：L适合什么样的
客服：单面L更适合单眼皮，小双，内双和肿眼泡眼型，可以贴出网红大眼的效果。这个是整体支撑 s比较短一些 适合局部调整
挖掘答案4:
用户：单眼皮贴L会不会太长啊
客服：宝，如果您不介意可以拍一张您眼型的照片，这边帮您推荐适合的双眼皮贴型号哦。单面M适合内双、略微肿眼泡；单面L适合单眼皮，可解决眼部松弛、下垂问题，提供强力提拉和支撑；l30适合本身是双眼皮但不是很宽且有点肿的情况
挖掘答案5:
用户：这种用m还是l合适呢
客服：单面L哦 宝
挖掘答案6:
用户：单眼皮贴L会不会太长啊
客服：宝，如果您不介意可以拍一张您眼型的照片，这边帮您推荐适合的双眼皮贴型号哦。单面M适合内双、略微肿眼泡；单面L适合单眼皮，可解决眼部松弛、下垂问题，提供强力提拉和支撑；l30适合本身是双眼皮但不是很宽且有点肿的情况
挖掘答案7:
用户：单眼皮确定是用单面L吗
客服：是的呢
挖掘答案8:
用户：m、l怎么选
客服：宝，如果您不介意可以拍一张您眼型的照片，这边帮您推荐适合的型号。单面S适合本身有双眼皮，可用于修饰调整；单面M适合小双、加大双眼皮宽度、单眼皮等，是大众首选通用型；单面L适合内双、纯单眼皮等，能贴出较大双眼皮，达到网红深邃效果，适合上镜拍照
挖掘答案9:
用户：这个选什么码呀
客服：宝，根据您的眼型情况建议您选择【L35】加大半月形，半月形适合大肿单眼型，可以起到调整双眼皮过高和过低的效果。
挖掘答案10:
用户：怎么选码
客服：宝，如果您不介意可以拍一张您眼型的照片，这边帮您推荐适合的型号。单面S适合本身有双眼皮，可用于修饰调整；单面M适合小双、加大双眼皮宽度、单眼皮等，是大众首选通用型；单面L适合内双、纯单眼皮等，能贴出较大双眼皮，达到网红深邃效果，适合上镜拍照
 
```

## 兜底答案
```

```

# 尺码推荐信息
```

```

# 可用接口列表
```
[NO_SOLUTION,BASIC_SCRIPT]
```

# 以下是用户和客服的对话session：
```系统：用户进线，新会话开始
系统：机器人接待中
用户：[用户正在查看商品]
系统：发送了一张卡片消息
系统：发送了一张卡片消息
用户：发送了一张商品卡，商品ID为3560068078253509185
系统：发送了一张卡片消息
系统：发送了一张卡片消息
客服：亲亲，很高兴为您服务，请问有什么可以帮您？
用户：双面的贴起来会不会很不自然
客服：发送了一张卡片消息
客服：双面款采用网纹仿肤设计，贴起来很自然隐形，支撑力和黏性都很好，适合眼皮脂肪厚或肿眼泡的用户哦~大家都说自然不反光，放心入✨
客服：发送了一张卡片消息
用户：假性双眼皮适合哪种
客服：假性双眼皮建议选单面S或单面M哦，单面S适合调整眼头眼尾，单面M适合小内双单眼皮，网纹仿肌纹理贴起来很隐形舒适😊
客服：发送了一张催拍卡，
[商品推荐列表开始]
推荐商品ID：3560068078253509185
- 商品基础信息：商品名称：素之然经典双眼皮贴女自然隐形防水防汗肤色轻薄服帖无痕蕾丝网状 商品属性：保质期:5年,使用方法:贴在眼皮上,是否临期:否,适合肤质:所有肤质,品牌:MOTONOZEN/素之然,产地:中国大陆,类型:蕾丝,颜色分类:肤色,条形码:4580521700017,产品名称:双眼皮贴,包装类型:普通装,生产企业名称:三创株式会社,
- 是否是预售商品：否
- 商品是否有运费险：是
- sku信息：[尺码：【一包无赠品】双面S（局部调整） ]（库存：45966，价格：19.80元）[尺码：【一包无赠品】双面M（加深双眼皮） ]（库存：47176，价格：19.80元）[尺码：【一包无赠品】双面L（适合多层眼皮） ]（库存：45709，价格：19.80元）[尺码：【一包无赠品】单面S（调整眼头眼尾） ]（库存：43859，价格：19.80元）[尺码：【一包无赠品】单面M（适合小内双单眼皮 调整眼皮宽度） ]（库存：32572，价格：19.80元）[尺码：【一包无赠品】单面L（适合内双肿眼泡） ]（库存：42154，价格：19.80元）
- 赠品信息：
- 优惠活动：（平台券-满20减10,）
- 商品印象词：

[商品推荐列表结束]

用户：单面 L 不合适吗

```

# 输出："""

    format_args = get_split_vars(sample_text)
    pprint(format_args)