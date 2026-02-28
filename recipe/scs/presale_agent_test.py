import pandas as pd
from recipe.scs.split import get_split_vars
from pprint import pprint
from recipe.scs.presale_agent import mixinfer_inference
from recipe.scs.presale_agent import get_template
from jinja2 import Template
from recipe.scs.rank_utils import parse_merge_result
df = pd.read_csv("/mlx/users/zhuzhanbiao.zzb/open_verl/human_check_data - p1.csv")

for _, row in df.iterrows():
    format_args = get_split_vars(row["user_prompt"])
    background_info, chat_history, current_chat = format_args["background_info"], format_args["chat_history"], format_args["current_chat"]
    psm = "ecom.qwen3.offline_data"
    system_prompt_template_str = get_template("recipe/scs/presale_rank.template")
    template = Template(system_prompt_template_str)
    successful_responses = row['其他候选（修改方案时参考用，修改时注意格式）'].split("##############################")
    print(f"[DEBUG] 成功响应数: {len(successful_responses)}")
    responses_for_ranking = [{"response": r, "index" : i+1 } for i, r in enumerate(successful_responses) if len(r.strip()) > 0]
    system_prompt = template.render(
        background_info=background_info,
        chat_history=chat_history,
        current_chat=current_chat,
        outputs=responses_for_ranking
    )
    prompt = ""
    ranking_response = mixinfer_inference(psm, system_prompt, prompt)
    # pprint(ranking_response)
    scores_result = parse_merge_result("", len(responses_for_ranking))
    sorted_responses = sorted(responses_for_ranking, key=lambda x: scores_result[x['index'] - 1], reverse=True)
    assert len(scores_result) == len(responses_for_ranking)
    print(background_info)
    print(chat_history)
    print(current_chat)
    print(f"分数",scores_result)
    for i, r in enumerate(sorted_responses):
        print(f"第{i+1}个响应: {r['response']} 分数: {scores_result[r['index'] - 1]}")
