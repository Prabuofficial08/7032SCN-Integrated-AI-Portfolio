import random

food_items = {
    "Rice": 300,
    "Pasta": 150,
    "Sandwich": 120,
    "Salad": 80
}

best_plan = {}
total_waste = 0

print("========================================")
print(" Food Preparation Optimisation System")
print("========================================")

for item, quantity in food_items.items():

    predicted_demand = int(quantity * random.uniform(0.80, 1.00))

    if quantity > predicted_demand:
        waste = quantity - predicted_demand
        optimised_quantity = quantity - waste
    else:
        waste = 0
        optimised_quantity = quantity

    best_plan[item] = optimised_quantity
    total_waste += waste

print("\nOptimised Food Preparation Plan")
print("--------------------------------")

for item, quantity in best_plan.items():
    print(f"{item}: {quantity} meals")

print("\nEstimated Food Waste Reduced:", total_waste, "meals")