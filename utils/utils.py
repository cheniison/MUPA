import re

def extract_description(problem: str):
    pos = problem.find('EXAMPLE\n')
    return problem[:pos]

'''
从 log 字符串中提取出模型在某道题上某个阶段的回答
'''
def extract_answer_explanation(log: str, problem_id: int):
    pattern_problem = f'run_test - now run test on problem_id={problem_id}\n'
    pattern_next_problem = f'run_test - now run test on problem_id='
    pattern_explanation = 'run_stage1a_explain - get explanation from LLM:\n'
    # 找到问题的位置
    pos_problem = log.find(pattern_problem)
    if pos_problem == -1:
        return None
    # 找到下一道问题的位置
    pos_next_problem = log.find(pattern_next_problem, pos_problem + len(pattern_problem))
    if pos_next_problem == -1:
        pos_next_problem = len(log)
    # 提取出问题的 log
    log = log[pos_problem:pos_next_problem]
    # 找到 explanation 的位置
    pos_explanation_start = log.find(pattern_explanation)
    if pos_explanation_start == -1:
        return None
    pos_explanation = pos_explanation_start + len(pattern_explanation)
    # 找到下一条 log 的位置（时间格式）
    log_time_pattern = r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}'
    match = re.search(log_time_pattern, log[pos_explanation:])
    if match:
        pos_next_log = pos_explanation + match.start()
    else:
        pos_next_log = len(log)
    return log[pos_explanation:pos_next_log].strip()

def extract_answer_solution(log: str, problem_id: int):
    pattern_problem = f'run_test - now run test on problem_id={problem_id}\n'
    pattern_next_problem = f'run_test - now run test on problem_id='
    pattern_solution = 'run_stage3_solution - get solution from LLM:\n'
    # 找到问题的位置
    pos_problem = log.find(pattern_problem)
    if pos_problem == -1:
        return None
    # 找到下一道问题的位置
    pos_next_problem = log.find(pattern_next_problem, pos_problem + len(pattern_problem))
    if pos_next_problem == -1:
        pos_next_problem = len(log)
    # 提取出问题的 log
    log = log[pos_problem:pos_next_problem]
    # 找到 solution 的位置
    pos_solution_start = log.find(pattern_solution)
    if pos_solution_start == -1:
        return None
    pos_solution = pos_solution_start + len(pattern_solution)
    # 找到下一条 log 的位置（时间格式）
    log_time_pattern = r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}'
    match = re.search(log_time_pattern, log[pos_solution:])
    if match:
        pos_next_log = pos_solution + match.start()
    else:
        pos_next_log = len(log)
    return log[pos_solution:pos_next_log].strip()