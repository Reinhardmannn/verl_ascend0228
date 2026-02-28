import re

def extract_emojis(text):
    # 匹配 emoji 的正则表达式
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # 表情符号
        "\U0001F300-\U0001F5FF"  # 符号 & 图形
        "\U0001F680-\U0001F6FF"  # 交通工具 & 地图符号
        "\U0001F1E0-\U0001F1FF"  # 国旗 (区域指示符)
        "\U00002700-\U000027BF"  # 杂项符号
        "\U0001F900-\U0001F9FF"  # 补充符号和象形文字
        "\U00002600-\U000026FF"  # 杂项符号
        "\U00002B00-\U00002BFF"  # 箭头等符号
        "]+",
        flags=re.UNICODE
    )
    return emoji_pattern.findall(text)

if __name__ == "__main__":
    s = "目前这款山姆一日卡没有特别的活动哦，但全国通用，5分钟内就能到账，您可以放心购买😊"
    emojis = extract_emojis(s)
    print("提取到的 emoji:", emojis)