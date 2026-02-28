from ast import Not
import json
import requests
from laplace import Client

psm2Client = {}
MAX_TRY_CNT = 5
def mixinfer_inference(psm, system_prompt: str, prompt: str, temperature: float = 0.1, max_tokens = 2048, stop = [], enable_thinking = True, type = 'raw'):
    cnt = 0
    if type not in ['raw', 'openai']:
        raise NotImplementedError
    while cnt < MAX_TRY_CNT:
        try:
            if type == 'raw':
                return mixinfer_raw_inference(psm, system_prompt, prompt, temperature, max_tokens, stop, enable_thinking)
            elif type == 'openai':
                return mixinfer_openai_inference(psm, system_prompt, prompt, temperature, max_tokens, stop, enable_thinking)
        except Exception as e:
            cnt += 1
            if cnt == MAX_TRY_CNT:
                raise Exception(f"mixinfer inference failed after {MAX_TRY_CNT} times")
            print(f"mixinfer inference failed, try {cnt} times")
            time.sleep(1)
            continue
    return ""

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
    
    
def build_inputs(prompts: list, **params: dict) -> dict:
    """A wrapper for better calling generation function.

    All the parameters except `prompts` can be passed with a single scalar, which will
    be expaned in a list passed into `matx_inference` function. The reason is that a
    batch of prompts should follow the same configuration.
    """
    inputs = {"prompt": prompts}
    batch_size = len(prompts)
    if params is not None:
        inputs["params"] = [json.dumps(params)] * batch_size
    return inputs

def mixinfer_raw_inference(psm, system_prompt: str, prompt: str, temperature: float = 0.1, max_tokens = 2048, stop = [], enable_thinking = True):        
        if psm not in psm2Client:
            psm2Client[psm] = Client(f"sd://{psm}")
        client = psm2Client[psm]
        prompt = "<|im_start|>system\n" + system_prompt + "<|im_end|>\n<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n" + "<think>\n\n</think>\n\n" if enable_thinking else ""
        prompts = [prompt]
        inputs = build_inputs(
            prompts=prompts,
            max_new_tokens=max_tokens,
            temperature = temperature
        )
        model_name = "ECOM_MFIP_SERVER"
        results = client.matx_inference(model_name, inputs)
        response = [output.decode('utf-8') for output in results.output_bytes_lists["output"]][0]
        return response
    
    
if __name__ == "__main__":
    psm = "data.ecom.scs_llm_presale_agent_qwen2_5_32b_0626?cluster=default&idc=lf"
    response = mixinfer_inference(psm, "你是一个助手", "你好", type = 'raw')
    print(response)
    
    
