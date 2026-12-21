"""Mind Reader AI: an ML pattern-learning game model.

The AI learns the player's shot pattern ball by ball using:
1. Overall shot frequency
2. A first-order Markov transition model (previous shot -> next shot)

It then predicts the next shot and guards that area.
"""

from collections import Counter, defaultdict

SHOTS = ["cover_drive", "pull_shot", "straight_drive", "flick", "sweep", "defence"]


class MindReaderAI:
    def __init__(self, shots=None):
        self.shots = shots or SHOTS
        self.frequency = Counter()
        self.transitions = defaultdict(Counter)
        self.last_shot = None
        self.balls_seen = 0

    def learn(self, shot: str) -> None:
        if shot not in self.shots:
            raise ValueError(f"Unknown shot: {shot}")
        if self.last_shot is not None:
            self.transitions[self.last_shot][shot] += 1
        self.frequency[shot] += 1
        self.last_shot = shot
        self.balls_seen += 1

    def predict(self):
        """Return (predicted_shot, confidence_percent, probabilities)."""
        scores = {}
        for shot in self.shots:
            # Laplace smoothing + frequency + Markov transition weight.
            score = 1.0 + self.frequency[shot]
            if self.last_shot is not None:
                score += 2.0 * self.transitions[self.last_shot][shot]
            scores[shot] = score

        total = sum(scores.values())
        probabilities = {shot: score / total for shot, score in scores.items()}
        predicted = max(probabilities, key=probabilities.get)
        return predicted, round(probabilities[predicted] * 100, 1), probabilities


if __name__ == "__main__":
    ai = MindReaderAI()
    demo_pattern = [
        "cover_drive", "cover_drive", "pull_shot",
        "cover_drive", "cover_drive", "pull_shot",
        "cover_drive",
    ]
    for ball, shot in enumerate(demo_pattern, start=1):
        predicted, confidence, _ = ai.predict()
        print(f"Ball {ball}: AI guards {predicted} ({confidence}%), player played {shot}")
        ai.learn(shot)

    predicted, confidence, probabilities = ai.predict()
    print(f"\nNext prediction: {predicted} ({confidence}% confidence)")
    print("Pattern table:", {k: round(v * 100, 1) for k, v in probabilities.items()})
