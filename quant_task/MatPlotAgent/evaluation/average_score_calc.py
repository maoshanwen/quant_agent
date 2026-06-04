import json
import re

directory_path = f'./your_workspace'

all_scores = []

for idx in range(1, 101):
    directory = f'{directory_path}/example_{idx}'
    log_file_path = directory + '/eval_4v_rollback.log'

    try:
        with open(log_file_path, 'r') as file:
            log_contents = file.read()
    except FileNotFoundError:
        print(f'Warning: {log_file_path} not found, skipping example_{idx}')
        continue

    # Parse EPR
    epr_match = re.search(r'\[EPR\]: (\d)', log_contents)
    epr = int(epr_match.group(1)) if epr_match else 0

    # Parse Code Score
    code_score_match = re.search(r'\[CODE_EVAL\].*?\[FINAL SCORE\]: (\d{1,3})', log_contents, re.DOTALL)
    code_score = int(code_score_match.group(1)) if code_score_match else 0

    # Parse Plot Score (VSR)
    plot_score_match = re.search(r'\[PLOT_EVAL\].*?\[FINAL SCORE\]: (\d{1,3})', log_contents, re.DOTALL)
    plot_score = int(plot_score_match.group(1)) if plot_score_match else 0

    # OS = (code_score + plot_score) / 2
    overall_score = (code_score + plot_score) / 2

    all_scores.append({
        'id': idx,
        'epr': epr,
        'code_score': code_score,
        'plot_score': plot_score,
        'overall_score': overall_score
    })

# Save detailed results
with open(f"{directory_path}/evaluation_results.json", 'w') as f:
    json.dump(all_scores, f, indent=4, ensure_ascii=False)

# Calculate aggregate metrics
n = len(all_scores)
if n == 0:
    print('No evaluation results found.')
else:
    epr_avg = sum(s['epr'] for s in all_scores) / n
    vsr_avg = sum(s['plot_score'] for s in all_scores) / n
    os_avg = sum(s['overall_score'] for s in all_scores) / n

    print(f'Total samples evaluated: {n}')
    print(f'EPR (Execution Pass Rate):    {epr_avg * 100:.2f}%')
    print(f'VSR (Visualization Score):    {vsr_avg:.2f}')
    print(f'OS  (Overall Score):          {os_avg:.2f}')

