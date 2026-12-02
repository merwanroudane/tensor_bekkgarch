"""Your first T-BEKK analysis in 60 seconds (simulated 2 x 2 matrix series).

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>
"""
import tensor_bekkgarch as tb

# 1. simulate 1,000 observations of a 2 x 2 matrix-valued series from the paper's design (7.1)
true = tb.TBEKKParams.paper_design()
X = tb.simulate_tbekk(true, T=1000, seed=42)        # array of shape (1000, 4): x_t = vec(X_t)

# 2. estimate the T-BEKK(1,1) model
res = tb.tbekk(X, dims=(2, 2))

# 3. look at the results
print(res.matrices_table())                          # estimates (standard errors), like Table 2
print(res.portmanteau([4, 8]))                       # model check (Section 5)
print(res.spillover_tests(modes=[2]))                # spillover tests for mode 2 (Section 4)
