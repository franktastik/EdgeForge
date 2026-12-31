#include "Vprojection.h"
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const int lanes = std::atoi(argv[1]);
    if (lanes != 1 && lanes != 4 && lanes != 8) return 2;
    Vprojection d;
    auto tick = [&]() { d.clk=0; d.eval(); d.clk=1; d.eval(); };
    int test=-1, cycle=0;
    auto check = [&](bool ok, const char* msg) {
        if (!ok) {
            std::cerr << "FAIL lanes=" << lanes << " test=" << test
                      << " cycle=" << cycle << " " << msg << std::endl;
            std::exit(1);
        }
    };
    d.start=d.we_x=d.we_w=0;
    d.reset=1; tick(); d.reset=0;
    check(!d.busy && !d.valid && !d.done,"initial reset");
    std::mt19937 rng(2026);
    int w[512]={}, x[32]={};
    const int cycles=512/lanes;
    for (test=0; test<1000; ++test) {
        // Reuse each random matrix for eight independent vectors.
        if (test<8 || test%8==0) {
            for (int &v:w) v=test<4 ? (test<2 ? -8 : 7) : int(rng()%16)-8;
            d.we_w=1;
            for (int a=0;a<64;++a) {
                uint32_t word=0;
                for (int i=0;i<8;++i) word |= (uint32_t(w[8*a+i])&15u)<<(4*i);
                d.addr=a; d.wdata=word; tick();
            }
            d.we_w=0;
        }
        for (int &v:x) v=test<4 ? (test%2 ? 127 : -128) :
                           test==4 ? 0 : int(rng()%256)-128;
        d.we_x=1;
        for (int a=0;a<4;++a) {
            uint64_t word=0;
            for (int i=0;i<8;++i) word |= (uint64_t(x[8*a+i])&255u)<<(8*i);
            d.addr=a; d.xdata=word; tick();
        }
        d.we_x=0;
        if (test==0) {
            d.start=1; tick(); d.start=0;
            for (int i=0;i<cycles/2;++i) tick();
            d.reset=1; tick(); d.reset=0;
            check(!d.busy && !d.valid && !d.done,"abort");
        }
        d.start=1; tick(); d.start=0;
        check(d.busy && !d.valid && !d.done,"start");
        int row=0;
        for (cycle=1;cycle<=cycles;++cycle) {
            // Attempt to overwrite the final word and restart mid-operation.
            d.we_w=d.we_x=d.start=(cycle==2 || cycle==3);
            d.addr=cycle==2 ? 63 : 3;
            d.wdata=0; d.xdata=0; tick();
            check(d.valid==(cycle%(32/lanes)==0),"valid timing");
            check(d.busy==(cycle<cycles) && d.done==(cycle==cycles),"completion timing");
            if (d.valid) {
                check(d.index==row,"row order");
                int64_t ref=0;
                for (int j=0;j<32;++j) ref+=int64_t(w[row*32+j])*x[j];
                if (d.result!=uint32_t(ref)) {
                    std::cerr<<"row "<<row<<" expected "<<ref<<" got "<<int32_t(d.result)<<"\n";
                    check(false,"dot product");
                }
                ++row;
            }
        }
        check(row==16,"output count");
        tick(); check(!d.done && !d.valid && !d.busy,"idle");
    }
    d.final();
    std::cout<<"PASS lanes="<<lanes<<" vectors=1000 outputs=16000 compute_cycles="<<cycles<<"\n";
}
