"""
Configuration settings for the Language Evolution Simulator
"""

class CONFIG:
    # World generation
    GRID_W = 50
    GRID_H = 40
    
    LAND_PROB_INIT = 0.15    # initial random land probability
    ISLAND_BIAS = 0.4       # pushes land toward center (0..1)
    SMOOTH_STEPS = 6        # cellular automata smoothing passes
    
    # Display
    CANVAS_W = 1400
    CANVAS_H = 900
    
    # Language evolution
    STARTER_WORDS = [
        ["k", "i", "t"],
        ["m", "a", "n"],
        ["w", "a", "t", "e", "r"]
    ]
    
    # Probabilities
    P_MUTATE = 0.004
    P_SPREAD = 0.18          # Increased from 0.12 for faster spread
    P_BORROW = 0.08
    P_LANGUAGE_SPLIT = 0.001
    P_LONG_DISTANCE_SPREAD = 0.002  # New: probability of long-distance spread
    P_PRESTIGE_DRIFT = 0.15  # Probability of prestige change per tick
    
    # Mutation weights (mutate / delete / add)
    MUTATE_OP_WEIGHTS = (0.5, 0.25, 0.25)
    
    # Feature distance parameters
    ADD_SWEET_DIST = 2.5
    ADD_SWEET_BETA = 0.8
    MUTATE_ALPHA = 0.6
    
    # Borrowing parameters
    PRESTIGE_THRESHOLD = 0.7
    ADAPTATION_STRENGTH = 0.8
    
    # Prestige drift parameters
    PRESTIGE_DRIFT_MAGNITUDE = 0.008  # Maximum change per drift event
    PRESTIGE_DRIFT_BIAS = 0.5        # Bias toward middle value (0.5)
    PRESTIGE_MIDDLE_BIAS_STRENGTH = 0.03  # Strength of pull toward middle value
    
    # Long-distance interaction parameters
    LONG_DISTANCE_RANGE = 8    # Maximum distance for long-distance spread
    LONG_DISTANCE_MIN = 3      # Minimum distance to be considered long-distance
    
    # Language contiguity parameters
    CONTIGUITY_STRICT = True   # Enforce strict contiguity for languages
    CONTIGUITY_ENFORCE_INTERVAL = 1  # Check contiguity every N ticks
    
    # Display
    DRAW_BOUNDARIES = True
    MAX_FONT_PX = 8
    MIN_FONT_PX = 3
    
    # Console output
    PRINT_STATS = True
    STATS_INTERVAL = 50
    LEADERBOARD_TOPK = 8