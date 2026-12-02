"""Creates a test set for sorting visualisation."""
import random
def generate_test_list(size=15, min_value=1, max_value=100):
    """Generates a random set of integers for sorting visualisation.

    Args:
        size (int): The size of the test set to generate.
        min_value (int): The minimum value of the integers in the test set.
        max_value (int): The maximum value of the integers in the test set.

    Returns:
        list: A set of random integers.
    """
    random_list = list()
    while len(random_list) < size:
        x = random.randint(min_value, max_value)
        if x not in random_list:
            random_list.append(x)
    
    return random_list 