# How to test
# Start with integration tests
# Run a mock inspect eval where the model does a bunch of stuff and see if it correctly gets cached read writes

# Setup:
# Two models, model A and model B
# Each message is 100 tokens
# Model A write M1, gets fed M1, writes M2, gets fed M1+M2 (at this point M1 should be cached, M2 shouldn't be)
# Model A gets fed just M2 (nothing should be cached, since M2 is not cached without M1 preceding it)
# Model A gets fed half of M1 (should be cached)
# Model A gets fed half of M1, then another random message Mx (only half of M1 should be cached)

# Caching unit test
# Ensure that cache works correctly
# Create a message, change different aspects, make sure cache is invalidated correctly (cut off at the correct point)
# Make sure you can extend messages without invalidating the cache
# Make sure you can create copies of the messsage with a different ID that don't invalidate the cache
# Make sure that cache ratios are correct. Send a message twice with the first one cached and make sure that this is correctly reflected in the cache ratio


# TODO: think about edge cases
