#pragma once
#include <ax_engine_api.h>
#include <ax_sys_api.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
namespace fs=std::filesystem;
using Bytes=std::vector<uint8_t>;
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
void require(bool yes,const std::string& msg){if(!yes)throw std::runtime_error(msg);}
void check(int rc,const char* name){if(rc)throw std::runtime_error(std::string(name)+" rc="+std::to_string(rc));}
Bytes read(const fs::path& p){std::ifstream f(p,std::ios::binary|std::ios::ate);require(bool(f),"read "+p.string());auto n=f.tellg();require(n>=0,"size");Bytes b(static_cast<size_t>(n));f.seekg(0);if(!b.empty())f.read((char*)b.data(),b.size());require(bool(f),"short read");return b;}
void write(const fs::path& p,const Bytes& b){fs::create_directories(p.parent_path());std::ofstream f(p,std::ios::binary);f.write((const char*)b.data(),b.size());require(bool(f),"write "+p.string());}
float from_bf(uint16_t x){uint32_t bits=uint32_t(x)<<16;float f;std::memcpy(&f,&bits,4);return f;}
uint16_t to_bf(float x){uint32_t bits;std::memcpy(&bits,&x,4);return uint16_t((bits+0x7fff+((bits>>16)&1))>>16);}
Bytes add_bf(const Bytes& a,const Bytes& b){require(a.size()==b.size()&&a.size()%2==0,"BF16 add size");Bytes out(a.size());for(size_t i=0;i<a.size();i+=2){uint16_t x,y,z;std::memcpy(&x,a.data()+i,2);std::memcpy(&y,b.data()+i,2);float v=from_bf(x)+from_bf(y);require(std::isfinite(v),"nonfinite DS sum");z=to_bf(v);std::memcpy(out.data()+i,&z,2);}return out;}
struct Buffers{AX_ENGINE_IO_T io{};std::vector<AX_ENGINE_IO_BUFFER_T> in,out;
 Buffers(AX_ENGINE_IO_INFO_T* info){in.resize(info->nInputSize);out.resize(info->nOutputSize);io.pInputs=in.data();io.nInputSize=in.size();io.pOutputs=out.data();io.nOutputSize=out.size();
  try{for(size_t i=0;i<in.size();++i)alloc(in[i],info->pInputs[i].nSize);for(size_t i=0;i<out.size();++i)alloc(out[i],info->pOutputs[i].nSize);}catch(...){release();throw;}}
 void alloc(AX_ENGINE_IO_BUFFER_T& b,uint32_t n){b.nSize=n;check(AX_SYS_MemAllocCached(&b.phyAddr,&b.pVirAddr,n,128,(const AX_S8*)"cpp_language_probe"),"MemAllocCached");}
 void release(){for(auto* v:{&in,&out})for(auto& b:*v)if(b.pVirAddr){AX_SYS_MemFree(b.phyAddr,b.pVirAddr);b.pVirAddr=nullptr;}}
 ~Buffers(){release();}
};
