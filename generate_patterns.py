#!/usr/bin/env python3
"""
Generate sample game history data for pattern learning.

This script creates a JSON file with patterns from "hundreds of games"
showing what people typically play after certain sequences.

Format:
{
  "(prev_choice1, prev_choice2)": {"rock": count, "paper": count, "scissors": count},
  ...
}
"""

import json
import random
from collections import defaultdict


def generate_game_data(num_games: int = 500) -> dict:
    """Generate realistic game history with patterns."""
    patterns = defaultdict(lambda: defaultdict(int))
    
    # Simulate games with some human biases
    # (real players often repeat or counter predictably)
    choices = ["rock", "paper", "scissors"]
    
    for _ in range(num_games):
        # Start with random choice
        prev1 = random.choice(choices)
        prev2 = random.choice(choices)
        
        # Generate next moves with some bias
        for _ in range(random.randint(3, 10)):
            # 40% chance to repeat previous choice
            if random.random() < 0.4:
                next_choice = prev2
            # 30% chance to play counter to previous choice
            elif random.random() < 0.3 / 0.6:
                counters = {"rock": "paper", "paper": "scissors", "scissors": "rock"}
                next_choice = counters[prev2]
            # 30% random
            else:
                next_choice = random.choice(choices)
            
            key = (prev1, prev2)
            patterns[key][next_choice] += 1
            
            prev1 = prev2
            prev2 = next_choice
    
    # Convert to JSON-serializable format
    result = {}
    for (prev1, prev2), counts in patterns.items():
        key = str((prev1, prev2))
        result[key] = dict(counts)
    
    return result


if __name__ == "__main__":
    print("Generating game history patterns...")
    data = generate_game_data(500)
    
    # Save to file
    with open("game_patterns.json", "w") as f:
        json.dump(data, f, indent=2)
    
    print(f"✅ Generated patterns for {len(data)} sequences")
    print("📁 Saved to: game_patterns.json")
    print("\nExample pattern:")
    for key, val in list(data.items())[:1]:
        print(f"  After {key}: {val}")
