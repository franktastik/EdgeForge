#include "Vengine.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace std;
using Vec=vector<double>;
static Vengine d;
static long long ticks=0, spills=0, cold_reads=0, hot_reads=0;
void tick(){d.clk=0; d.eval(); d.clk=1; d.eval(); ++ticks;}
void require(bool ok){if(!ok) throw runtime_error("simulation invariant failed");}
Vec readvec(istream& f,int n){
    vector<float> a(n); f.read((char*)a.data(),4*n);
    return Vec(a.begin(),a.end());
}
double scale(const double* p,int n,int limit){
    double m=0; for(int i=0;i<n;++i) m=max(m,abs(p[i]));
    return m==0 ? 1 : m/limit;
}
// Tiles match the original 16x32 core. Pad both axes with zeros.
struct Matrix {
    int r,c;
    Vec s;
    vector<uint32_t> words;
    Matrix(istream& f,int rows,int cols):r(rows),c(cols),s(r){
        Vec w=readvec(f,r*c);
        for(int i=0;i<r;++i) s[i]=scale(&w[i*c],c,7);
        for(int a=0;a<r;a+=16) for(int b=0;b<c;b+=32)
          for(int i=a;i<a+16;++i) for(int j=b;j<b+32;j+=8){
            uint32_t u=0;
            if(i<r) for(int k=0;k<8 && j+k<c;++k)
                u|=(uint32_t(lround(w[i*c+j+k]/s[i]))&15u)<<(4*k);
            words.push_back(u);
          }
    }
    Vec operator()(const Vec& x)const{
        require(int(x.size())==c);
        double m=scale(x.data(),c,127);
        vector<uint64_t> inputs(((c+31)/32)*4);
        for(int j=0;j<c;++j) inputs[j/8]|=(uint64_t(lround(x[j]/m))&255u)<<(8*(j%8));
        Vec out(r); int p=0;
        for(int a=0;a<r;a+=16) for(int b=0;b<c;b+=32){
            d.we_w=1;
            for(int j=0;j<64;++j){
                d.addr=j; d.wdata=words[p++]; d.we_x=j<4;
                if(j<4) d.xdata=inputs[b/8+j];
                tick();
            }
            d.we_w=0; d.start=1; tick(); d.start=0;
            for(int j=1;j<=64;++j){
                tick(); require(d.valid==(j%4==0));
                if(d.valid){
                    require(d.index==j/4-1);
                    if(a+d.index<r) out[a+d.index]+=int32_t(d.result);
                }
            }
            require(d.done);
        }
        for(int i=0;i<r;++i) out[i]*=s[i]*m;
        return out;
    }
};
Vec norm(Vec x,const Vec& g,int l){
    double t=0; for(double z:x)t+=z*z;
    t=sqrt(t/64+1e-5);
    for(int i=0;i<64;++i)x[i]=x[i]/t*g[l*64+i];
    return x;
}
void rotate_pos(Vec& x,int pos){
    for(int i=0;i<int(x.size());i+=2){
        double t=pos/pow(10000.,(i%8)/8.), a=x[i], b=x[i+1];
        x[i]=a*cos(t)-b*sin(t); x[i+1]=a*sin(t)+b*cos(t);
    }
}
struct Fault{};
struct Window {
    int capacity;
    vector<Vec> cold;
    explicit Window(int n):capacity(n){}
    void select(int layer,int pos,int i){d.slot=(layer*12+pos%12)*64+i;}
    Vec read(int layer,int pos,int current){
        require(pos<=current);
        if(pos<int(cold.size())){++cold_reads;return cold.at(pos);}
        ++hot_reads;
        Vec kv(64);
        for(int i=0;i<64;++i){
            select(layer,pos,i); d.eval();
            if(d.corrupt)throw Fault{};
            uint64_t bits=d.fetched; memcpy(&kv[i],&bits,8);
        }
        return kv;
    }
    void append(int l,int p,const Vec& kv,bool flip){
        // Zero selects a time-varying budget. Evict only when pressured.
        // On expansion keep prior spills cold, and fill slots with new rows.
        int budget=capacity ? capacity : ((p/16)%2 ? 3 : 12);
        while(p-int(cold.size())>=budget){
            int oldest=int(cold.size());
            cold.push_back(read(l,oldest,p-1)); ++spills;
        }
        for(int i=0;i<64;++i){
            select(l,p,i); uint64_t bits;
            memcpy(&bits,&kv[i],8); d.payload=bits; d.store_kv=1; tick();
        }
        d.store_kv=0;
        if(flip){select(l,p,3); d.inject=1; tick(); d.inject=0;}
    }
};
Vec attention(Vec q,const vector<Vec>& cache){
    Vec y(64);
    for(int h=0;h<8;++h){
        int j=(h/2)*8;
        Vec scores; double total=0;
        for(auto& kv:cache){
            double t=0; for(int i=0;i<8;++i)t+=q[h*8+i]*kv[j+i];
            scores.push_back(t/sqrt(8.));
        }
        double peak=*max_element(scores.begin(),scores.end());
        for(auto& z:scores){z=exp(z-peak); total+=z;}
        for(size_t p=0;p<cache.size();++p)for(int i=0;i<8;++i)
            y[h*8+i]+=scores[p]/total*cache[p][32+j+i];
    }
    return y;
}
int main(int argc,char** argv){
    require(argc==4);
    int steps=stoi(argv[1]),cap=stoi(argv[2]),fault=stoi(argv[3]);
    require(steps>0 && steps<=512 && cap>=0 && cap<=12 && fault>=-1 && fault<steps);
    ifstream f("data/stories260K.bin",ios::binary);
    f.exceptions(ios::badbit|ios::failbit);
    int header[7]; f.read((char*)header,28);
    int expected[]={64,172,5,8,4,512,512}; require(equal(header,header+7,expected));
    auto emb=readvec(f,512*64), an=readvec(f,320);
    auto group=[&](int r,int c){vector<Matrix> a;for(int l=0;l<5;++l)a.emplace_back(f,r,c);return a;};
    auto Q=group(64,64),K=group(32,64),V=group(32,64),O=group(64,64);
    auto fn=readvec(f,320);
    auto A=group(172,64),B=group(64,172),C=group(172,64);
    auto last=readvec(f,64); f.seekg(28); Matrix head(f,512,64);
    d.reset=1; tick(); d.reset=0;
    int recoveries=0;
    for(;;)try{
        vector<Window> windows(5,Window(cap));
        ofstream out("run.bin",ios::binary|ios::trunc);
        out.exceptions(ios::badbit|ios::failbit);
        int token=1;
        for(int p=0;p<steps;++p){
            Vec x(emb.begin()+token*64,emb.begin()+token*64+64);
            for(int l=0;l<5;++l){
                auto n=norm(x,an,l);
                auto q=Q[l](n),kv=K[l](n),v=V[l](n);
                rotate_pos(q,p); rotate_pos(kv,p);
                kv.insert(kv.end(),v.begin(),v.end());
                windows[l].append(l,p,kv,l==2 && p==fault && !recoveries);
                vector<Vec> history;
                for(int t=0;t<=p;++t) history.push_back(windows[l].read(l,t,p));
                auto z=O[l](attention(q,history));
                for(int i=0;i<64;++i)x[i]+=z[i];
                n=norm(x,fn,l); auto a=A[l](n),c=C[l](n);
                for(int i=0;i<172;++i)a[i]=a[i]/(1+exp(-a[i]))*c[i];
                z=B[l](a); for(int i=0;i<64;++i)x[i]+=z[i];
            }
            auto logits=head(norm(x,last,0));
            token=int(max_element(logits.begin(),logits.end())-logits.begin());
            out.write((char*)logits.data(),512*8);
        }
        out.close(); break;
    } catch(Fault&){
        require(!recoveries && fault>=0); ++recoveries;
        d.reset=1; tick(); d.reset=0;
        cerr<<"Parity error detected, discarding partial output and replaying from BOS\n";
    }
    require(recoveries==(fault>=0));
    cout<<"window="<<cap<<" ticks="<<ticks<<" spills="<<spills<<" hot_reads="<<hot_reads
        <<" cold_reads="<<cold_reads<<" replays="<<recoveries<<endl;
    d.final();
}
