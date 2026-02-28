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

    if len(results) < num:
        results = [0] * num
    return results

