import os
from llm.llm_handler import llm, deepseekcoder
from llm.prompts import *
from utils.utils import *
from evaluate.code_runner import stage4_code_test_python, problem_set
from tqdm import tqdm
import json
import logging

api_key_deepseek = os.environ.get("DEEPSEEK_API_KEY", "")

logging.basicConfig(filename="tmpfiles/deepseekcoder_py.log", level=logging.INFO, filemode="a", format = '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s - %(message)s')

def run_test(model:llm, problem_id):

    logging.info(f"now run test on problem_id={problem_id}")
    
    problem = problem_set.iloc[problem_id]['description']
    time_limit_second = problem_set.iloc[problem_id]['time_limit_second']
    
    # stage 4 (python)
    code_results_python = []
    for i in range(5):
        model_code = model.run_stage4_code_python(problem, info=f"[{i}]")
        code_result = stage4_code_test_python(problem_id, model_code, time_limit_second*2, prefix="deepseekcoder")
        code_results_python.append(code_result)

    return {
            "stage4_code_result_python": code_results_python
            }

model_deepseekcoder = deepseekcoder(api_key_deepseek)

for pid in tqdm(range(0, len(problem_set))):
    result = run_test(model_deepseekcoder, pid)
    with open(f'./results/deepseekcoder_py/{pid}.json', 'w') as f:
        json.dump(result, f, ensure_ascii=True, indent=4)