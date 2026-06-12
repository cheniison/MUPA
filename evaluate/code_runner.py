import pandas as pd
import re
import os
import subprocess
import logging

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
problem_set = pd.read_pickle(f"{base_dir}/cf_problems.pickle")

def compare(content: str, std: str):
    a = re.sub(r'\s+', ' ', content.lower()).strip()
    b = re.sub(r'\s+', ' ', std.lower()).strip()
    if a == b:
        return True, "Accepted"
    else:
        return False, "Wrong answer"

def examine_solve_example(model_output, std_output):
    if(std_output is None):
        logging.info("examine_solve_example: this problem does not have example_output.")
        return False
    return compare(str(model_output), str(std_output))[0]

def clear_tmp_files(prefix):
    subprocess.run(f"rm -f {base_dir}/tmpfiles/{prefix}_tmp.cpp", shell=True)
    subprocess.run(f"rm -f {base_dir}/tmpfiles/{prefix}_tmp.py", shell=True)
    subprocess.run(f"rm -f {base_dir}/tmpfiles/{prefix}_tmp", shell=True)
    subprocess.run(f"rm -f {base_dir}/tmpfiles/{prefix}_tmp.in", shell=True)
    subprocess.run(f"rm -f {base_dir}/tmpfiles/{prefix}_tmp.out", shell=True)

def stage4_code_test_cpp(problem_id, code, time_limit, prefix):

    FILE_CPP = f"{base_dir}/tmpfiles/{prefix}_tmp.cpp"
    FILE_EXECUTABLE = f"{base_dir}/tmpfiles/{prefix}_tmp"
    FILE_INPUT = f"{base_dir}/tmpfiles/{prefix}_tmp.in"
    FILE_OUTPUT = f"{base_dir}/tmpfiles/{prefix}_tmp.out"

    contest_id, idx = re.split("\_|\.", problem_set.iloc[problem_id]['title'])[:2]
    test_case_count = len(os.listdir(f"{base_dir}/testcases/{contest_id}_{idx}")) // 2

    ### compile
    with open(FILE_CPP, "w") as f:
        f.write(code)
    cmd = f"g++ {FILE_CPP} -o {FILE_EXECUTABLE} -std=c++2a -O2 -DONLINE_JUDGE"
    try:
        subprocess.run(cmd, shell=True, check=True)
    except Exception as e:
        logging.info("CODE JUDGE: compile error!")
        subprocess.run(f"rm -f {FILE_CPP}", shell=True)
        return False, "Compile Error"
    
    ### Public tests
    for i in range(len(problem_set.iloc[problem_id]['public_tests']['input'])):
        with open(FILE_INPUT, "w") as fin:
            fin.write(problem_set.iloc[problem_id]['public_tests']['input'][i])
        try:
            with open(FILE_INPUT, "r") as fin:
                with open(FILE_OUTPUT, "w") as fout:
                    subprocess.run(FILE_EXECUTABLE, stdin=fin, stdout=fout, check=True, timeout=time_limit, shell=False)
                with open(FILE_OUTPUT, "r") as fout:
                    myout = fout.read()
                stdout = problem_set.iloc[problem_id]['public_tests']['output'][i]
                res, message = compare(myout, stdout)
                if res is not True:
                    raise Exception(message)
        except Exception as e:
            logging.info(f"CODE JUDGE: failed public tests. Test case {i+1}: {e}")
            clear_tmp_files(prefix)
            return False, f"Failed public tests on test case {i+1}: {e}"

    ### Generated tests
    for i in range(1, test_case_count+1):
        try:
            with open(f"{base_dir}/testcases/{contest_id}_{idx}/test{i}.in", "r") as fin:
                with open(FILE_OUTPUT, "w") as fout:
                    subprocess.run(FILE_EXECUTABLE, stdin=fin, stdout=fout, check=True, timeout=time_limit, shell=False)
                with open(FILE_OUTPUT, "r") as fout:
                    myout = fout.read()
                with open(f"{base_dir}/testcases/{contest_id}_{idx}/test{i}.out") as stdfout:
                    stdout = stdfout.read()
                res, message = compare(myout, stdout)
                if res is not True:
                    raise Exception(message)
        except Exception as e:
            logging.info(f"CODE JUDGE: failed generated tests. Test case {i}: {e}")
            clear_tmp_files(prefix)
            return False, f"Failed generated tests on testcase {i}: {e}"
            
    logging.info("CODE JUDGE: Accepted!")
    clear_tmp_files(prefix)
    return True, "Accepted"

def stage4_code_test_python(problem_id, code, time_limit, prefix):

    FILE_PYTHON = f"{base_dir}/tmpfiles/{prefix}_tmp.py"
    FILE_INPUT = f"{base_dir}/tmpfiles/{prefix}_tmp.in"
    FILE_OUTPUT = f"{base_dir}/tmpfiles/{prefix}_tmp.out"

    contest_id, idx = re.split("\_|\.", problem_set.iloc[problem_id]['title'])[:2]
    test_case_count = len(os.listdir(f"{base_dir}/testcases/{contest_id}_{idx}")) // 2

    ### Save code
    with open(FILE_PYTHON, "w") as f:
        f.write(code)
    
    ### Public tests
    for i in range(len(problem_set.iloc[problem_id]['public_tests']['input'])):
        with open(FILE_INPUT, "w") as fin:
            fin.write(problem_set.iloc[problem_id]['public_tests']['input'][i])
        try:
            with open(FILE_INPUT, "r") as fin:
                with open(FILE_OUTPUT, "w") as fout:
                    subprocess.run(f"python {FILE_PYTHON}", stdin=fin, stdout=fout, check=True, timeout=time_limit, shell=True)
                with open(FILE_OUTPUT, "r") as fout:
                    myout = fout.read()
                stdout = problem_set.iloc[problem_id]['public_tests']['output'][i]
                res, message = compare(myout, stdout)
                if res is not True:
                    raise Exception(message)
        except Exception as e:
            logging.info(f"CODE JUDGE: failed public tests. Test case {i+1}: {e}")
            clear_tmp_files(prefix)
            return False, f"Failed public tests on test case {i+1}: {e}"

    ### Generated tests
    for i in range(1, test_case_count+1):
        try:
            with open(f"{base_dir}/testcases/{contest_id}_{idx}/test{i}.in", "r") as fin:
                with open(FILE_OUTPUT, "w") as fout:
                    subprocess.run(f"python {FILE_PYTHON}", stdin=fin, stdout=fout, check=True, timeout=time_limit, shell=True)
                with open(FILE_OUTPUT, "r") as fout:
                    myout = fout.read()
                with open(f"{base_dir}/testcases/{contest_id}_{idx}/test{i}.out") as stdfout:
                    stdout = stdfout.read()
                res, message = compare(myout, stdout)
                if res is not True:
                    raise Exception(message)
        except Exception as e:
            logging.info(f"CODE JUDGE: failed generated tests. Test case {i}: {e}")
            clear_tmp_files(prefix)
            return False, f"Failed generated tests on testcase {i}: {e}"
            
    logging.info("CODE JUDGE: Accepted!")
    clear_tmp_files(prefix)
    return True, "Accepted"