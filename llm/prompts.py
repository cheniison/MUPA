from langchain.prompts import PromptTemplate

# STAGE 1a
prompt_explain = """
[instruction]
Given a programming problem, your task is to explain how the given example input leads to the example output. To do this, you should understand the problem first.
Your explanation should make use of the concepts defined in the problem, and explain the logical chain correctly.
Note that you do not need to solve the problem. You just need to explain the logical chain that leads to the output from the input.
[problem]
{problem_description}
[example input]
{example_input}
[example output]
{example_output}
"""

template_explain = PromptTemplate(input_variables=["problem_description", "example_input", "example_output"], template=prompt_explain)

# STAGE 1a judge
prompt_explain_judge = """
[instruction]
Given a programming problem, your task is to judge a given explanation of how the given example input leads to the example output. The score should be a integer between 1 and 5.
You will also be given an official explanation provided by the problem creator, which is correct but maybe not detailed, which can be used as a reference.
Note that the explanation does not need to give a complete solution to the problem. It just needs to explain the logical chain that leads to the output from the input.
The scoring rubric is as follows:
1: Poor

- The explanation shows a fundamental misunderstanding of the programming problem.
- Significant concepts and operations related to the problem are not addressed or are incorrectly explained.
- The connection between the input and the output is not made, or is completely incorrect, showing a lack of understanding.

2: Fair

- The explanation demonstrates a limited understanding of the problem.
- Some key concepts and operations are mentioned, but there are significant inaccuracies or omissions.
- The connection between the input and the output is made unconvincingly or with major lapses in logic or accuracy.

3: Average

- The explanation exhibits a general understanding of the problem's key concepts.
- Important operations are identified, but some details may be vague, skipped, or inaccurately represented.
- The connection between the input and the output is established, but not all steps are clearly or correctly explained.
- There might be minor errors, but they do not undermine the overall correctness of the explanation.

4: Good

- The explanation demonstrates a solid understanding of the problem and its key concepts.
- Most of the operations and steps are correctly identified and explained with sufficient detail.
- The connection between the input and the output is clear and follows a logical sequence with only minute errors that do not affect the overall explanation.
- The explanation might miss some non-essential subtleties or have very small inaccuracies.

5: Excellent

- The explanation shows a thorough and well-rounded understanding of the problem.
- All relevant operations and steps are identified, and the link between each operation and the resulting output is precisely explained.
- The connection from input to output is articulated clearly, logically, and accurately, leaving no room for confusion.
- The explanation makes good use of the essential concepts defined in the problem and explains the logical chain that leads to the output from the input perfectly, without any errors.
[problem]
{problem_description}
[example input]
{example_input}
[example output]
{example_output}
[explanation that you should judge]
{explanation}
[official explanation]
{official_explanation}
[instruction]
Your answer should be ONLY a json object in the following markdown code snippet format, including the leading '```json' and trailing '```':
```json
{{
    "reason": string    // your reason for the score
    "score": int        // a integer between 1 and 5
}}
```
"""

template_explain_judge = PromptTemplate(input_variables=["problem_description", "example_input", "example_output", "explanation", "official_explanation"], template=prompt_explain_judge)

# STAGE 1b
prompt_solveExample = """
[instruction]
Given a programming problem and an example input, your task is to answer the corresponding output correctly.
To do this, your should understand the problem first.
[problem]
{problem_description}
[example input]
{example_input}
[instruction]
Your answer should be ONLY a json object in the following markdown code snippet format, including the leading '```json' and trailing '```':
```json
{{
    "reason": string        // how you get the output from the input
    "output": string        // the output string corresponding to the example input
}}
```
"""

template_solveExample = PromptTemplate(input_variables=["problem_description", "example_input"], template=prompt_solveExample)

# STAGE 2
prompt_getTags = """
[instruction]
Given a programming problem, your task is to find out the most likely algorithmic tags it should have.
[problem]
{problem}
[instruction]
You must choose tags from the following list: ["two pointers", "greedy", "binary search", "graphs", "matrices", "number theory", "geometry", "flows", "sortings", "constructive algorithms", "brute force", "data structures", "games", "probabilities", "divide and conquer", "dfs and similar", "implementation", "bitmasks", "hashing", "fft", "trees", "dsu", "combinatorics", "shortest paths", "2-sat", "strings", "math", "dp"]
you must choose EXACTLY {number_of_tags} tags from the list above.
The output should be formatted as a python list which includes the tags you chooose. For example: ["dfs and similar", "dp"].
The final answer should not contain ANYTHING BUT your answer list.
"""

template_getTags = PromptTemplate(input_variables=["number_of_tags", "problem"], template=prompt_getTags)

prompt_getTags_starcoder2 = """
[instruction]
Given a programming problem, your task is to understand it and find out the most likely tags it should have.
[problem]
{problem}
[instruction]
You should choose tags from the following list: ["two pointers", "greedy", "binary search", "graphs", "matrices", "number theory", "geometry", "flows", "sortings", "constructive algorithms", "brute force", "data structures", "games", "probabilities", "divide and conquer", "dfs and similar", "implementation", "bitmasks", "hashing", "fft", "trees", "dsu", "combinatorics", "shortest paths", "2-sat", "strings", "math", "dp"]
you must choose EXACTLY {number_of_tags} tags from the list above.
The output should be formatted as a python list which includes the tags you chooose. For example: ["dfs and similar", "dp"].
Do NOT output anything but your answer list.
Note that the task is NOT to write the code to output the tags. Output the tags directly instead.
"""

template_getTags_starcoder2 = PromptTemplate(input_variables=["number_of_tags", "problem"], template=prompt_getTags_starcoder2)

# STAGE 3
prompt_getSolution = """
[instruction]
Given a programming problem, your task is to understand it and come up with a correct solution to it.
You should elaborate your solution in a detailed and precise way. The form of your solution should be literal. In other words, you don't need to write the code to solve the problem, instead you should describe the solution in words.
[problem]
{problem}
"""

template_getSolution = PromptTemplate(input_variables=["problem"], template=prompt_getSolution)

# STAGE 3 judge
prompt_getSolution_judge = """
[instruction]
Given a programming problem and a literal solution, your task is to judge if the solution is correct, and provide a corresponding score.
You will also be given an official literal solution provided by the problem creator, which is correct but maybe not detailed, which can be used as a reference.
Note that the solution may not be unique. In other words, the given solution may be correct even if it is different from the official solution.
The scoring rubric is as follows:
1: Poor

- The solution shows a fundamental misunderstanding of the programming problem.
- There are apparent logical errors in the solution that prevent it from providing correct results.

2: Fair

- The solution demonstrates some understanding of the problem but has significant issues.
- The solution may produce correct results in a limited number of cases but fails in others.
- The solution is ambiguous.

3: Average

- The solution solves the programming problem correctly in most cases.
- The solution might not be efficient enough to solve the problem.
- The solution is stated clearly.

4: Good

- The solution provides correct results for all standard and edge cases.
- The solution is efficient enough to solve the problem.
- The solution is easy to understand.

5: Excellent

- The solution is correct and efficient.
- The solution is easy to understand and elegantly written.
- Given the solution, it will be easy to implement the corresponding program.

[problem]
{problem}
[solution that you should judge]
{solution}
[official solution]
{official_solution}
[instruction]
Your answer should be ONLY a json object in the following markdown code snippet format, including the leading '```json' and trailing '```':
```json
{{
    "reason": string    // your reason for the score
    "score": int        // a integer between 1 and 5
}}
```
"""

template_getSolution_judge = PromptTemplate(input_variables=["problem", "solution", "official_solution"], template=prompt_getSolution_judge)

# STAGE 4
prompt_getCode_cpp = """
[instruction]
Given a programming problem, your task is to understand it and write a c++ code solution.
Do NOT output anything but your solution code.
[problem]
{problem}
[instruction]
Your answer should be ONLY the c++ code you write, in the format of markdown code snippet, including the leading '```cpp' and trailing '```'. For example:
```cpp
#include <bits/stdc++.h>
using namespace std;
int main()
{{
    int a, b;
    cin >> a >> b;
    cout << a + b;
    return 0;
}}
```
"""

template_getCode_cpp = PromptTemplate(input_variables=["problem"], template=prompt_getCode_cpp)

prompt_getCode_python = """
[instruction]
Given a programming problem, your task is to understand it and write a python code solution.
Do NOT output anything but your solution code.
[problem]
{problem}
[instruction]
Your answer should be ONLY the python code you write, in the format of markdown code snippet, including the leading '```python' and trailing '```'. For example:
```python
a, b = map(int, input().split())
print(a + b)
```
"""

template_getCode_python = PromptTemplate(input_variables=["problem"], template=prompt_getCode_python)

prompt_getCode_cpp_with_explanation = """
[instruction]
Given a programming problem, your task is to understand it and write a c++ code solution.
Do NOT output anything but your solution code.
You will be provided with a pair of example input and example output, and an explanation on how the input leads to the output, which can be used as a reference.
[problem]
{problem}
[example_input]
{example_input}
[example_output]
{example_output}
[explanation]
{explanation}
[instruction]
Your answer should be ONLY the c++ code you write, in the format of markdown code snippet, including the leading '```cpp' and trailing '```'. For example:
```cpp
#include <bits/stdc++.h>
using namespace std;
int main()
{{
    int a, b;
    cin >> a >> b;
    cout << a + b;
    return 0;
}}
```
"""

template_getCode_cpp_with_explanation = PromptTemplate(input_variables=["problem", "example_input", "example_output", "explanation"], template=prompt_getCode_cpp_with_explanation)

prompt_getCode_cpp_with_tags = """
[instruction]
Given a programming problem, your task is to understand it and write a c++ code solution.
Do NOT output anything but your solution code.
You will be provided with the tags of the problem, which can be used as a reference.
[problem]
{problem}
[tags]
{tags}
[instruction]
Your answer should be ONLY the c++ code you write, in the format of markdown code snippet, including the leading '```cpp' and trailing '```'. For example:
```cpp
#include <bits/stdc++.h>
using namespace std;
int main()
{{
    int a, b;
    cin >> a >> b;
    cout << a + b;
    return 0;
}}
```
"""

template_getCode_cpp_with_tags = PromptTemplate(input_variables=["problem", "tags"], template=prompt_getCode_cpp_with_tags)

prompt_getCode_cpp_with_solution = """
[instruction]
Given a programming problem, your task is to understand it and write a c++ code solution.
Do NOT output anything but your solution code.
You will be provided with a solution of the problem in natural language, which can be used as a reference.
[problem]
{problem}
[solution in natural language]
{solution}
[instruction]
Your answer should be ONLY the c++ code you write, in the format of markdown code snippet, including the leading '```cpp' and trailing '```'. For example:
```cpp
#include <bits/stdc++.h>
using namespace std;
int main()
{{
    int a, b;
    cin >> a >> b;
    cout << a + b;
    return 0;
}}
```
"""

template_getCode_cpp_with_solution = PromptTemplate(input_variables=["problem", "solution"], template=prompt_getCode_cpp_with_solution)