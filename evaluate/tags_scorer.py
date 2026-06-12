import logging

# calculate the score of the predicted tags 

def stage2_tag_score(pred, gold):
    if len(pred) != len(gold):
        logging.warning(f"tag_score: len(pred) != len(gold) !! pred={pred}, gold={gold}")
        return 0
    count_all, count_correct = len(gold), 0
    for tag in pred:
        if tag in gold:
            count_correct += 1
    return count_correct / count_all