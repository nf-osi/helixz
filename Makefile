CXX := g++
ARCH_FLAGS ?= -march=native
CXXFLAGS := -O3 -std=c++20 $(ARCH_FLAGS) -flto=auto -Wall -Wextra -Wno-unused-variable -Wno-unused-but-set-variable -pthread
LDLIBS := -lz
HDRS := src/sha256.hpp src/range_coder.hpp src/fastq_parser.hpp src/header_codec.hpp src/dna_codec.hpp src/qual_codec.hpp src/paq_qual_codec.hpp src/ref_dna_codec.hpp src/bio_lossy.hpp src/stream_io.hpp src/fast_codec.hpp src/vcf_codec.hpp src/bam_codec.hpp src/helixz_core.hpp

all: helixz

helixz: src/main.cpp $(HDRS)
	$(CXX) $(CXXFLAGS) src/main.cpp -o helixz $(LDLIBS)

lib: libhelixz.a

libhelixz.a: src/libhelixz.cpp include/helixz.h $(HDRS)
	$(CXX) -O3 -std=c++20 $(ARCH_FLAGS) -Wall -Wextra -Wno-unused-variable -Wno-unused-but-set-variable -pthread -Iinclude -c src/libhelixz.cpp -o src/libhelixz.o
	ar rcs libhelixz.a src/libhelixz.o

pgo: src/main.cpp $(HDRS)
	rm -rf /tmp/helixz_pgo
	$(CXX) $(CXXFLAGS) -fprofile-generate=/tmp/helixz_pgo src/main.cpp -o helixz $(LDLIBS)
	./helixz c -2 testdata/01_illumina_wgs_ERR022075.fastq /tmp/helixz_pgo_1.hxz
	./helixz d /tmp/helixz_pgo_1.hxz /tmp/helixz_pgo_1.fq
	./helixz c -1 testdata/08_human_wgs.fastq /tmp/helixz_pgo_2.hxz
	./helixz d /tmp/helixz_pgo_2.hxz /tmp/helixz_pgo_2.fq
	./helixz c -2 testdata/04_ont_minion_DRR1077572.fastq /tmp/helixz_pgo_3.hxz
	./helixz d /tmp/helixz_pgo_3.hxz /tmp/helixz_pgo_3.fq
	./helixz c -2 testdata/05_pacbio_sequel2_SRR23036722.fastq /tmp/helixz_pgo_4.hxz
	./helixz d /tmp/helixz_pgo_4.hxz /tmp/helixz_pgo_4.fq
	./helixz c -2 -r experiments/refs/ecoli_K12_MG1655.fa testdata/01_illumina_wgs_ERR022075.fastq /tmp/helixz_pgo_5.hxz
	./helixz d -r experiments/refs/ecoli_K12_MG1655.fa /tmp/helixz_pgo_5.hxz /tmp/helixz_pgo_5.fq
	$(CXX) $(CXXFLAGS) -fprofile-use=/tmp/helixz_pgo -fprofile-correction -Wno-missing-profile src/main.cpp -o helixz $(LDLIBS)
	rm -rf /tmp/helixz_pgo /tmp/helixz_pgo_*.hxz /tmp/helixz_pgo_*.fq

clean:
	rm -f helixz libhelixz.a src/libhelixz.o
