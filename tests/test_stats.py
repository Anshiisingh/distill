import random

from distill.stats import Alarm, Promotion


def test_clean_record_is_promoted_after_about_sixty_checks():
    bet = Promotion(limit=0.05, delta=0.05)
    while not bet.won:
        bet.see(False)
    assert 58 <= bet.checks <= 75


def test_promotion_rarely_accepts_code_that_is_too_often_wrong():
    # Looking after every check, the chance of ever promoting code at the limit must stay below 5%.
    rng, promoted = random.Random(1), 0
    for _ in range(2000):
        bet = Promotion(limit=0.05, delta=0.05)
        for _ in range(500):
            bet.see(rng.random() < 0.05)
            if bet.won:
                promoted += 1
                break
    assert promoted / 2000 <= 0.05


def test_alarm_is_quiet_at_the_limit_and_loud_above_it():
    rng, false, delays = random.Random(2), 0, []
    for _ in range(1000):
        bet = Alarm(limit=0.05, delta=0.01)
        for _ in range(300):
            bet.see(rng.random() < 0.05)
            if bet.won:
                false += 1
                break
        bet = Alarm(limit=0.05, delta=0.01)
        while not bet.won:
            bet.see(rng.random() < 0.5)
        delays.append(bet.checks)
    assert false / 1000 <= 0.02
    assert sorted(delays)[500] <= 10
