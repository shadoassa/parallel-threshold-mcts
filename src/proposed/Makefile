CXX      = mpic++
CXXFLAGS = -std=c++20 -O2
TARGET   = experiment_mpi
SRCS     = experiment_mpi.cpp lib_output.cpp

# v1 (マスター・ワーカー型)
$(TARGET): $(SRCS)
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(TARGET)

# ノード分散型 (MPI) / シミュレータ / テスト / 参照系列
DIST_HDRS = dist_msg.h dist_node.h dist_args.h dist_comm.h dist_sim.h ref_seq.h

experiment_dist: experiment_dist.cpp $(DIST_HDRS)
	$(CXX) $(CXXFLAGS) experiment_dist.cpp -o $@

sim_dist: sim_dist.cpp $(DIST_HDRS)
	c++ $(CXXFLAGS) sim_dist.cpp -o $@

test_dist: test_dist.cpp $(DIST_HDRS)
	c++ $(CXXFLAGS) test_dist.cpp -o $@

ref_trace: ref_trace.cpp $(DIST_HDRS)
	c++ $(CXXFLAGS) ref_trace.cpp -o $@

dist: experiment_dist sim_dist test_dist ref_trace

clean:
	rm -f $(TARGET) experiment_dist sim_dist test_dist ref_trace result_np*.txt break.txt
