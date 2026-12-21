# Mind Reader AI

An AI/ML game where the AI learns the player's shot pattern ball by ball and tries to guard the next shot before it is played.

## Problem
Can a simple ML model learn a human player's habits in real time and predict the next move?

## What I built
- Playable shot-by-shot cricket game
- AI brain view showing prediction %, confidence and pattern table
- Frequency learning: which shots the player plays most
- Markov transition learning: what usually comes after the previous shot
- Python version of the same ML model in this repo

## Tech
Python, machine learning concepts, Markov model, frequency analysis, Laplace smoothing

## Run locally
```bash
python mind_reader.py
python -m pytest -q
```

## How it learns
1. Player chooses a shot.
2. AI updates shot frequency.
3. AI updates previous-shot -> next-shot transitions.
4. AI predicts the most likely next shot and guards that area.
5. Confidence improves as more balls are played.

## Author
Telajala Venkata Prasanth — Hyderabad, India
