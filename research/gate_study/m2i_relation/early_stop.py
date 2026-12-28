"""Validation-based stopping for one M2I pair predictor."""
import json
import math

MIN_EPOCH = 8
MAX_EPOCH = 25
PATIENCE = 4
MIN_GAIN = 0.002


def previous_scores(directory, pair, state):
    if 'validation_scores' in state:
        scores = state['validation_scores']
    else:
        # Checkpoints predating early stopping only kept the best score.
        by_epoch = {}
        with (directory / f'{pair}.log').open() as stream:
            for line in stream:
                if line.startswith('{"pair"'):
                    row = json.loads(line)
                    if row['pair'] == pair:
                        by_epoch[row['epoch']] = row['val']['macro_f1']
        scores = [by_epoch[i] for i in range(1, state['epoch'] + 1)]
    if len(scores) != state['epoch'] or max(scores) != state['best']:
        raise ValueError(f'{pair}: checkpoint and validation history disagree')
    return scores


def decision(scores):
    if not scores or not all(math.isfinite(score) for score in scores):
        raise ValueError('Missing or invalid validation macro-F1')
    best = scores[0]
    stale = 0
    for score in scores[1:]:
        stale = 0 if score >= best + MIN_GAIN else stale + 1
        best = max(best, score)
    epoch = len(scores)
    if epoch >= MAX_EPOCH:
        reason = 'epoch_limit'
    elif epoch >= MIN_EPOCH and stale >= PATIENCE:
        reason = 'early_stop'
    else:
        return None
    return dict(reason=reason, epoch=epoch, best_epoch=scores.index(best) + 1,
                best_macro_f1=best, stale_epochs=stale, min_gain=MIN_GAIN)


def finish(directory, result):
    path = directory / 'completion.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(result, indent=2) + '\n')
    temp.replace(path)
