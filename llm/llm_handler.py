from openai import OpenAI
import openai
import google.generativeai as genai
from google.generativeai.types import HarmBlockThreshold, HarmCategory
import logging
import time
import json
import os
from . import prompts
from tqdm import tqdm
from langchain_community.chat_models import ChatOpenAI
from transformers import LlamaForCausalLM, CodeLlamaTokenizer
import torch
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import dashscope
import random

class llm(object):
    
    def __init__(self):
        self.interval = 1           # time to sleep before invoke
        pass
    
    def run_stage1a_explain(self, problem_description, example_input, example_output):
        if(example_input is None or example_output is None):
            logging.info("explain: this problem does not have example_input/example_output.\n")
            return ""
        prompt_explain = prompts.template_explain.format(problem_description=problem_description,
                                                         example_input=example_input,
                                                         example_output=example_output)
        explanation = self.invoke(prompt_explain)
        logging.info(f"get explanation from LLM:\n{explanation}")
        return explanation
    
    def run_stage1a_explain_judge(self, problem_description, example_input, example_output, explanation, official_explanation):
        if(example_input is None or example_output is None or official_explanation is None):
            logging.info("explain judge: this problem does not have example_input/example_output/official_explanation.\n")
            return 0
        prompt_explain_judge = prompts.template_explain_judge.format(problem_description=problem_description,
                                                                     example_input=example_input,
                                                                     example_output=example_output,
                                                                     explanation=explanation,
                                                                     official_explanation=official_explanation)
        result = self.invoke(prompt_explain_judge)
        logging.info(f"get explain result from judge:\n{result}")
        result = "\n".join(result.split('\n')[1:-1])
        try:
            result_obj = json.loads(result)
            return result_obj['score']
        except Exception as e:
            print(f"json parse error in run_stage1a_explain_judge! err={e}")
            return None

    def run_stage1b_solve_example(self, problem_description, example_input):
        if(example_input is None):
            logging.info("solve_example: this problem does not have example_input.\n")
            return ""
        prompt_solveExample = prompts.template_solveExample.format(problem_description=problem_description,
                                                                   example_input=example_input)
        result = self.invoke(prompt_solveExample)
        logging.info(f"get solveExample result from LLM:\n{result}")
        st = result.find('```json') + len('```json') + 1
        ed = result.rfind('```')
        result_json = result[st:ed]
        try:
            result_obj = json.loads(result_json)
            return result_obj['output']
        except Exception as e:
            logging.error(f'JSON parse error in run_stage1b_solve_example: {e}')
            return ""
    
    def run_stage2_tags(self, problem, number_of_tags):
        prompt = prompts.template_getTags.format(problem=problem, number_of_tags=number_of_tags)
        result = self.invoke(prompt)
        logging.info(f"get tags from LLM:\n{result}")
        try:
            tags = eval(result)
        except Exception as e:
            logging.error(f"tags: eval failed!, error={e}")
            return []
        return tags
    
    def run_stage3_solution(self, problem):
        prompt = prompts.template_getSolution.format(problem=problem)
        result = self.invoke(prompt)
        logging.info(f"get solution from LLM:\n{result}")
        return result
    
    def run_stage3_solution_judge(self, problem, solution, official_solution):
        prompt = prompts.template_getSolution_judge.format(problem=problem,
                                                           solution=solution,
                                                           official_solution=official_solution)
        result = self.invoke(prompt)
        logging.info(f"get solution result from judge:\n{result}")
        st = result.find('```json') + len('```json') + 1
        ed = result.rfind('```')
        result = result[st:ed]
        try:
            result_obj = json.loads(result)
        except Exception as e:
            logging.error(f'JSON parse error in run_stage3_solution_judge: {e}')
            return None
        return result_obj['score']

    def run_stage4_code_cpp(self, problem, info=""):
        prompt = prompts.template_getCode_cpp.format(problem=problem)
        code = self.invoke(prompt)
        logging.info(f"{info}get cpp code from LLM: \n{code}")
        st = code.find('```cpp') + len('```cpp') + 1
        ed = code.rfind('```')
        if st == -1 or ed == -1:
            st = code.lower().find('[cpp]') + len('[cpp]') + 1            # for codellama-13b-instruct
            ed = code.lower().rfind('[/cpp]')
        code_inner = code[st:ed]
        return code_inner
    
    def run_stage4_code_python(self, problem, info=""):
        prompt = prompts.template_getCode_python.format(problem=problem)
        code = self.invoke(prompt)
        logging.info(f"{info}get python code from LLM: \n{code}")
        st = code.find('```python') + len('```python') + 1
        ed = code.rfind('```')
        if st == -1 or ed == -1:
            st = code.lower().find('[python]') + len('[python]') + 1            # for codellama-13b-instruct
            ed = code.lower().rfind('[/python]')
        code_inner = code[st:ed]
        return code_inner
    
    def run_stage4_code_cpp_with_explanation(self, problem, example_input, example_output, explanation, info=""):
        prompt = prompts.template_getCode_cpp_with_explanation.format(problem=problem, example_input=example_input, example_output=example_output, explanation=explanation)
        code = self.invoke(prompt)
        logging.info(f"{info}get cpp code from LLM: \n{code}")
        st = code.find('```cpp') + len('```cpp') + 1
        ed = code.rfind('```')
        code_inner = code[st:ed]
        return code_inner

    def run_stage4_code_cpp_with_tags(self, problem, tags, info=""):
        prompt = prompts.template_getCode_cpp_with_tags.format(problem=problem, tags=tags)
        code = self.invoke(prompt)
        logging.info(f"{info}get cpp code from LLM: \n{code}")
        st = code.find('```cpp') + len('```cpp') + 1
        ed = code.rfind('```')
        code_inner = code[st:ed]
        return code_inner
    
    def run_stage4_code_cpp_with_solution(self, problem, solution, info=""):
        prompt = prompts.template_getCode_cpp_with_solution.format(problem=problem, solution=solution)
        code = self.invoke(prompt)
        logging.info(f"{info}get cpp code from LLM: \n{code}")
        st = code.find('```cpp') + len('```cpp') + 1
        ed = code.rfind('```')
        code_inner = code[st:ed]
        return code_inner

    def invoke(self, input_str):
        raise NotImplementedError


class gpt_3p5(llm):

    def __init__(self, api_key):
        super().__init__()
        self.interval = 1
        self.client = OpenAI(api_key=api_key)
        self.token_usage = 0
        self.name = 'gpt-3.5-turbo-0125'

    def invoke(self, input_str):
        while True:
            try:
                return self.invoke_inner(input_str)
            except Exception as e:
                logging.error(f"error in invoking {self.name}, err={e}")
                time.sleep(30)

    def invoke_inner(self, input_str):
        global openai_token_usage
        logging.info(f"Invoking {self.name}, prompt:\n{input_str}")
        time.sleep(self.interval)
        chat_completions_res = self.client.chat.completions.create(
            model = "gpt-3.5-turbo-0125",
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": input_str}
            ]
        )
        self.token_usage += chat_completions_res.usage.total_tokens
        return chat_completions_res.choices[0].message.content

class gpt_4(llm):

    def __init__(self, api_key):
        super().__init__()
        self.interval = 1
        self.client = OpenAI(api_key=api_key)
        self.token_usage = 0
        self.name = 'gpt-4o-2024-08-06'

    def invoke(self, input_str):
        while True:
            try:
                return self.invoke_inner(input_str)
            except Exception as e:
                logging.error(f"error in invoking {self.name}, err={e}")
                time.sleep(30)

    def invoke_inner(self, input_str):
        global openai_token_usage
        logging.info(f"Invoking {self.name}, prompt:\n{input_str}")
        time.sleep(self.interval)
        chat_completions_res = self.client.chat.completions.create(
            model = "gpt-4o-2024-08-06",
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": input_str}
            ]
        )
        self.token_usage += chat_completions_res.usage.total_tokens
        return chat_completions_res.choices[0].message.content

class o1_mini(llm):

    def __init__(self, api_key):
        super().__init__()
        self.interval = 1
        self.client = OpenAI(api_key=api_key)
        self.token_usage = 0
        self.name = 'o1-mini'

    def invoke(self, input_str):
        while True:
            try:
                return self.invoke_inner(input_str)
            except openai.BadRequestError as e:
                if e.message.startswith("Error code: 400 - {'error': {'message': 'Invalid prompt: your prompt was flagged as potentially violating our usage policy."):
                    logging.error(f"BadRequstError in invoking {self.name}, err={e}")
                    return ""
            except Exception as e:
                logging.error(f"error in invoking {self.name}, err={e}")
                time.sleep(30)

    def invoke_inner(self, input_str):
        global openai_token_usage
        logging.info(f"Invoking {self.name}, prompt:\n{input_str}")
        time.sleep(self.interval)
        chat_completions_res = self.client.chat.completions.create(
            model = "o1-mini",
            messages = [
                {"role": "user", "content": input_str}
            ]
        )
        self.token_usage += chat_completions_res.usage.total_tokens
        return chat_completions_res.choices[0].message.content

class gemini(llm):

    def __init__(self, api_key):
        super().__init__()
        self.interval = 3
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-1.5-flash')

    def invoke_inner(self, input_str):
        logging.info(f"Invoking gemini, prompt:\n{input_str}")
        time.sleep(self.interval)
        try:
            response = self.model.generate_content(input_str,
                                                safety_settings=
                                                {
                                                        HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
                                                        HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                                                        HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                                                        HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE
                                                }
            )
            return response.text
        except Exception as e:
            logging.error(f"error in invoking gemini! err={e}")
            raise Exception()

    def invoke(self, input_str):
        retry_count = 0
        while retry_count < 2:
            try:
                response = self.invoke_inner(input_str)
                return response
            except Exception as e:
                retry_count += 1
                logging.warning(f"failed to invoke gemini, retry_count={retry_count}")
        return ""
    
class codellama(llm):

    def __init__(self, size):
        if size not in ['7b', '13b']:
            raise NotImplementedError
        super().__init__()
        self.name = f'CodeLlama-{size}-Instruct-hf'
        self.size = size
        self.tokenizer = CodeLlamaTokenizer.from_pretrained(f"/root/autodl-tmp/zhouziyu/LLMs/{self.name}",
                                                            padding_side='left')
        self.model = LlamaForCausalLM.from_pretrained(f"/root/autodl-tmp/zhouziyu/LLMs/{self.name}",
                                                      torch_dtype=torch.bfloat16,
                                                      device_map="auto",
                                                      attn_implementation="flash_attention_2")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
    def invoke(self, input_str):
        logging.info(f"Invoking {self.name}, prompt:\n{input_str}")
        prompt = f"[INST] {input_str} \n PLEASE NOTE THE RESTRICTION ON OUTPUT FORMAT. \n [/INST]"
        input_ids = self.tokenizer([prompt],
                                    max_length=1024,
                                    truncation=True,
                                    return_tensors="pt").to("cuda")
        generated_ids = self.model.generate(**input_ids,
                                            do_sample=True,
                                            max_length=2048,
                                            pad_token_id=self.tokenizer.eos_token_id,
                                            temperature=0.6,
                                            top_p=0.8)
        res = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        st = res.find("[/INST]") + len("[/INST]")
        return res[st:].strip()

class starcoder2(llm):

    def __init__(self):
        super().__init__()
        self.name = 'starcoder2-15b-instruction'
        self.tokenizer = AutoTokenizer.from_pretrained("/root/dataDisk/home/zhouziyu/LLMs/starcoder2-15b-instruct-v0.1")
        self.sampling_params = SamplingParams(temperature=0.6, top_p=0.8, repetition_penalty=1.1, max_tokens=2048)
        self.model = LLM(model="/root/dataDisk/home/zhouziyu/LLMs/starcoder2-15b-instruct-v0.1", gpu_memory_utilization=0.9)
    
    def invoke(self, input_str):
        logging.info(f"Invoking {self.name}, prompt:\n{input_str}")
        messages = [
            {"role": "user", "content": input_str}
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        outputs = self.model.generate([prompt], self.sampling_params, use_tqdm=False)
        result = outputs[0].outputs[0].text
        return result

    def run_stage2_tags(self, problem, number_of_tags):
        prompt = prompts.template_getTags_starcoder2.format(problem=problem, number_of_tags=number_of_tags)
        result = self.invoke(prompt)
        logging.info(f"get tags from LLM:\n{result}")
        try:
            tags = eval(result)
        except Exception as e:
            logging.error(f"tags: eval failed!, error={e}")
            return []
        return tags

class wizardcoder(llm):

    def __init__(self):
        super().__init__()
        self.name = 'WizardCoder-15B-V1.0'
        self.tokenizer = AutoTokenizer.from_pretrained("/root/dataDisk/home/zhouziyu/LLMs/WizardCoder-15B-V1.0")
        self.sampling_params = SamplingParams(temperature=0.6, top_p=0.8, repetition_penalty=1.05, max_tokens=2048)
        self.model = LLM(model="/root/dataDisk/home/zhouziyu/LLMs/WizardCoder-15B-V1.0", gpu_memory_utilization=0.9)

    def invoke(self, input_str):
        logging.info(f"Invoking {self.name}, prompt:\n{input_str}")
        prompt = f'''Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{input_str}\n\n### Response:\n'''
        outputs = self.model.generate([prompt], self.sampling_params, use_tqdm=False)
        result = outputs[0].outputs[0].text
        return result
    
class deepseekcoder(llm):

    def __init__(self, api_key):
        super().__init__()
        self.interval = 1
        self.name = 'DeepSeek-Coder-V2-Instruct'
        self.client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    
    def invoke(self, input_str):
        logging.info(f"Invoking {self.name}, prompt:\n{input_str}")
        response = self.client.chat.completions.create(
            model="deepseek-coder",
            messages=[
                {"role": "system", "content": "You are a helpful assistant"},
                {"role": "user", "content": input_str},
            ],
            stream=False
        )
        try:
            return response.choices[0].message.content
        except Exception as e:
            logging.error(f"error in invoking {self.name}! err={e}, response={response}")
            raise Exception()

class deepseek_r1(llm):

    def __init__(self, api_key):
        super().__init__()
        self.interval = 1
        self.name = 'DeepSeek-R1'
        self.client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
        self.token_usage = 0

    def invoke(self, input_str):
        logging.info(f"Invoking {self.name}, prompt:\n{input_str}")
        response = self.client.chat.completions.create(
            model="deepseek-reasoner",
            messages=[
                {"role": "user", "content": input_str},
            ],
            stream=False
        )
        try:
            logging.info(f"get reasoning content from {self.name}:\n{response.choices[0].message.reasoning_content}")
            self.token_usage += response.usage.total_tokens
            return response.choices[0].message.content
        except Exception as e:
            logging.error(f"error in invoking {self.name}! err={e}, response={response}")
            raise Exception()

class codeqwen(llm):

    def __init__(self, api_key):
        super().__init__()
        dashscope.api_key = api_key
        self.interval = 2
        self.name = 'codeqwen1.5-7b-chat'

    def invoke(self, input_str):
        logging.info(f"Invoking {self.name}, prompt:\n{input_str}")
        messages = [
            {'role': 'user', 'content': input_str}
        ]
        response = dashscope.Generation.call(
            'codeqwen1.5-7b-chat',
            messages=messages,
            seed=random.randint(1, 10000),
            result_format='message'
        )
        try:
            return response.output.choices[0].message.content
        except Exception as e:
            logging.error(f"error in invoking {self.name}! err={e}, response={response}")
            raise Exception()
        
class codeqwen_local(llm):
    
    def __init__(self):
        super().__init__()
        self.name = 'CodeQwen1.5-7B-Chat'
        self.tokenizer = AutoTokenizer.from_pretrained("/root/dataDisk/home/zhouziyu/LLMs/CodeQwen1.5-7B-Chat")
        self.sampling_params = SamplingParams(temperature=0.6, top_p=0.8, repetition_penalty=1.05, max_tokens=2048)
        self.model = LLM(model="/root/dataDisk/home/zhouziyu/LLMs/CodeQwen1.5-7B-Chat", gpu_memory_utilization=0.8)

    def invoke(self, input_str):
        logging.info(f"Invoking {self.name}, prompt:\n{input_str}")
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": input_str}
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        outputs = self.model.generate([prompt], self.sampling_params, use_tqdm=False)
        result = outputs[0].outputs[0].text
        return result

class qwen2p5(llm):

    def __init__(self, api_key):
        super().__init__()
        self.name = 'qwen2.5-72b-instruct'
        self.interval = 1
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )

    def invoke(self, input_str):
        logging.info(f"Invoking {self.name}, prompt:\n{input_str}")
        response = self.client.chat.completions.create(
            model="qwen2.5-72b-instruct",
            messages=[
            {'role': 'system', 'content': 'You are a helpful assistant.'},
            {'role': 'user', 'content': input_str}]
        )
        try:
            return response.choices[0].message.content
        except Exception as e:
            logging.error(f"error in invoking {self.name}! err={e}, response={response}")
            raise Exception()
        
class DeepSeek_R1_Distill_Qwen_7B_local(llm):

    def __init__(self):
        super().__init__()
        self.name = 'DeepSeek-R1-Distill-Qwen-7B'
        self.sampling_params = SamplingParams(temperature=0.6, top_p=0.8, repetition_penalty=1.05, max_tokens=8192)
        self.model = LLM(model="/root/autodl-tmp/data/DeepSeek-R1-Distill-Qwen-7B", gpu_memory_utilization=0.35)

    def invoke(self, input_str):
        logging.info(f"Invoking {self.name}, prompt:\n{input_str}")
        conversation = [
            {
                "role": "user", 
                "content": f"[instruction]\nPlease reason step by step. Initiate your response with \"<think>\\n\" at the beginning of output.\n{input_str}\n",
            }
        ]
        outputs = self.model.chat(conversation, self.sampling_params)
        result = outputs[0].outputs[0].text
        # 分离 <think> </think>
        answer_pos = result.rfind("</think>") + len("</think>")
        logging.info(f"get reasoning content from {self.name}:\n{result[:answer_pos]}\n")
        return result[answer_pos:].strip()