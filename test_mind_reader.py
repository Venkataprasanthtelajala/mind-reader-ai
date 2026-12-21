from mind_reader import MindReaderAI


def test_ai_learns_frequent_shot():
    ai = MindReaderAI()
    for shot in ["cover_drive", "cover_drive", "cover_drive", "pull_shot"]:
        ai.learn(shot)
    predicted, confidence, probabilities = ai.predict()
    assert predicted == "cover_drive"
    assert confidence > 0
    assert abs(sum(probabilities.values()) - 1.0) < 1e-9
