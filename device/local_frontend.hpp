#pragma once
#include "third_party/json.hpp"
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
extern "C" {
void* hf_tokenizer_load(const char*);
char* hf_tokenizer_encode(void*,const char*);
void hf_tokenizer_string_free(char*);
void hf_tokenizer_destroy(void*);
}
namespace localfront {
using Json=nlohmann::json;
inline Json read_json(const fs::path& p){std::ifstream f(p);require(bool(f),"read JSON "+p.string());Json j;f>>j;return j;}
inline Bytes read_file(const fs::path& p){std::ifstream f(p,std::ios::binary);require(bool(f),"read file "+p.string());return Bytes(std::istreambuf_iterator<char>(f),{});}
inline void save_json(const fs::path& p,const Json& j){fs::create_directories(p.parent_path());std::ofstream f(p);f<<j.dump(2)<<'\n';require(bool(f),"write JSON "+p.string());}
inline std::string trim(std::string s){
 static const std::vector<std::string> spaces={" ","\t","\r","\n","\v","\f","\x1c","\x1d","\x1e","\x1f","\xc2\x85","\xc2\xa0","\xe1\x9a\x80","\xe2\x80\x80","\xe2\x80\x81","\xe2\x80\x82","\xe2\x80\x83","\xe2\x80\x84","\xe2\x80\x85","\xe2\x80\x86","\xe2\x80\x87","\xe2\x80\x88","\xe2\x80\x89","\xe2\x80\x8a","\xe2\x80\xa8","\xe2\x80\xa9","\xe2\x80\xaf","\xe2\x81\x9f","\xe3\x80\x80"};
 bool changed=true;while(changed){changed=false;for(auto& w:spaces){if(s.size()>=w.size()&&s.compare(0,w.size(),w)==0){s.erase(0,w.size());changed=true;}if(s.size()>=w.size()&&s.compare(s.size()-w.size(),w.size(),w)==0){s.resize(s.size()-w.size());changed=true;}}}return s;
}
inline std::string join(const std::vector<std::string>& values,const std::string& separator){std::string out;for(auto& v:values){if(!out.empty())out+=separator;out+=v;}return out;}
inline std::vector<std::string> labels(const Json& q){std::vector<std::string> out;if(q.is_array()){for(auto& v:q){require(v.is_string(),"query labels must be strings");auto s=trim(v.get<std::string>());if(!s.empty())out.push_back(s);}}else{require(q.is_string(),"query must be text or text array");std::string s=q.get<std::string>();std::string part;for(size_t i=0;i<s.size();++i){unsigned char c=s[i];if(c=='\n'||c=='\r'||c=='\v'||c=='\f'||c==0x1c||c==0x1d||c==0x1e){auto v=trim(part);if(!v.empty())out.push_back(v);part.clear();}else part+=s[i];}auto v=trim(part);if(!v.empty())out.push_back(v);}return out;}
inline std::string prompt(const Json& c){
 std::string task=trim(c.value("task",std::string("matting")));std::transform(task.begin(),task.end(),task.begin(),[](unsigned char x){return std::tolower(x);});
 Json q=c.value("query",Json(""));auto ll=labels(q);std::string text=q.is_string()?trim(q.get<std::string>()):join(ll," ");std::string phrase=text;if(!text.empty()&&std::string(".?!").find(text.back())==std::string::npos)phrase+='.';
 if(task=="detection")return "Locate all the instances that match the following description: "+join(ll,". ")+".";
 if(task=="referring")return "Locate the instances that match the following description: "+phrase;
 if(task=="point")return "point to: "+join(ll,". ");
 if(task=="count_box")return "How many "+(text.empty()?"objects":text)+" in the image? Please count them with boxes.";
 if(task=="count_point")return "How many "+(text.empty()?"objects":text)+" in the image?";
 if(task=="segmentation"||task=="matting")return "Locate the instances that match the following description and provide the alpha mattes: "+phrase;
 if(task=="ocr")return "detect all the word in the box format";
 if(task=="ocr_grounding")return "Locate the following text in the image: "+text;
 if(task=="freeform")return text;
 if(task=="visual_prompt"){
  auto dims=c.at("image_size").get<std::vector<int>>();require(dims.size()==2&&dims[0]>0&&dims[1]>0,"original image size");std::vector<std::string> boxes;
  for(auto& box:c.value("reference_boxes",Json::array())){require(box.is_array()&&box.size()>=4,"reference box");std::string values;for(int i=0;i<4;++i){double v=box[i].get<double>()/dims[i%2]*1000.;require(std::isfinite(v),"finite reference coordinate");int n=int(std::clamp(v,0.,1000.));values+="<"+std::to_string(n)+">";}boxes.push_back(values);}
  return "Locate all similar objects in the image based on the reference boxes: <ref>object 1</ref><box>"+join(boxes,",")+"</box>";
 }throw std::runtime_error("unknown task: "+task);
}
struct Assets{
 fs::path directory;Json settings;void* tokenizer=nullptr;int fd=-1;const uint8_t* embedding=nullptr;size_t embedding_size=0;double init_ms=0;
 explicit Assets(const fs::path& path):directory(path){auto t=Clock::now();settings=read_json(path/"runtime_config.json");tokenizer=hf_tokenizer_load((path/"tokenizer.json").c_str());require(tokenizer!=nullptr,"load HF Tokenizers 0.22.2");fd=open((path/"embeddings.bf16.bin").c_str(),O_RDONLY);require(fd>=0,"open local BF16 embedding table");struct stat st{};require(fstat(fd,&st)==0,"embedding stat");embedding_size=st.st_size;require(embedding_size==size_t(settings.at("vocab_size").get<unsigned>())*4096,"embedding table shape");auto* p=mmap(nullptr,embedding_size,PROT_READ,MAP_SHARED,fd,0);require(p!=MAP_FAILED,"mmap embeddings");embedding=(const uint8_t*)p;init_ms=elapsed(t);}
 ~Assets(){if(embedding)munmap((void*)embedding,embedding_size);if(fd>=0)close(fd);if(tokenizer)hf_tokenizer_destroy(tokenizer);}
 Json encode(const std::string& text){require(text.find('\0')==std::string::npos,"NUL is unsupported in prompts");char* raw=hf_tokenizer_encode(tokenizer,text.c_str());require(raw!=nullptr,"tokenizer result");Json j;try{j=Json::parse(raw);}catch(...){hf_tokenizer_string_free(raw);throw;}hf_tokenizer_string_free(raw);require(!j.contains("error"),j.value("error",std::string("tokenizer error")));return j;}
 Bytes row(unsigned token)const{require(token<settings.at("vocab_size").get<unsigned>(),"embedding token id");return Bytes(embedding+size_t(token)*4096,embedding+size_t(token+1)*4096);}
};
struct Prepared{std::vector<uint32_t> ids,pos;Bytes embeddings;unsigned rope_next=0;Json metadata;};
inline Prepared prepare(Assets& a,const Json& request,const fs::path& out){
 auto begin=Clock::now();Prepared p;auto instruction=prompt(request);std::string before="<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|>",after="<|vision_end|>"+instruction+"<|im_end|>\n<|im_start|>assistant\n";
 std::string chat=before;for(unsigned i=0;i<400;++i)chat+="<|image_pad|>";chat+=after;
 auto t=Clock::now();auto encoded=a.encode(chat);double tokenize=elapsed(t);p.ids=encoded.at("ids").get<std::vector<uint32_t>>();unsigned count=p.ids.size(),image=a.settings.at("image_token_id");require(count<=1280&&count+request.value("max_new_tokens",256u)<=2047,"compiled context capacity");
 t=Clock::now();p.pos.resize(count*3);unsigned current=0,image_count=0;for(unsigned i=0;i<count;){if(p.ids[i]!=image){for(unsigned d=0;d<3;++d)p.pos[d*count+i]=current;++current;++i;continue;}require(!image_count&&i+400<=count,"one image with 400 tokens");for(unsigned r=0;r<20;++r)for(unsigned col=0;col<20;++col){unsigned j=i+r*20+col;require(p.ids[j]==image,"contiguous visual tokens");p.pos[j]=current;p.pos[count+j]=current+r;p.pos[count*2+j]=current+col;++image_count;}i+=400;current+=20;}require(image_count==400,"400 image tokens");p.rope_next=current;double positions=elapsed(t);
 t=Clock::now();p.embeddings.resize(count*4096);for(unsigned i=0;i<count;++i){require(p.ids[i]<a.settings.at("vocab_size").get<unsigned>(),"prompt vocabulary id");memcpy(p.embeddings.data()+i*4096,a.embedding+size_t(p.ids[i])*4096,4096);}double embedding_ms=elapsed(t);
 p.metadata={{"preparation_device","AX650"},{"implementation","C++ with Hugging Face Tokenizers 0.22.2 native library"},{"prompt",instruction},{"prompt_tokens",count},{"image_tokens",image_count},{"rope_next",p.rope_next},{"mrope_delta",int(p.rope_next)-int(count)},{"network_requests",0},{"embedding_table","local mmap BF16 [152680,2048]"},{"timing_ms",{{"assets_init",a.init_ms},{"tokenization",tokenize},{"position_encoding",positions},{"embedding_lookup",embedding_ms},{"preparation_work",elapsed(begin)}}}};
 fs::create_directories(out);save_json(out/"preparation.json",p.metadata);
 auto write=[&](const char* name,const void* data,size_t size){std::ofstream f(out/name,std::ios::binary);f.write((const char*)data,size);require(bool(f),"frontend output");};
 write("prompt_ids.bin",p.ids.data(),count*4);write("prompt_positions.bin",p.pos.data(),count*12);write("prompt_embeddings.bin",p.embeddings.data(),p.embeddings.size());write("chat_expanded.txt",chat.data(),chat.size());std::string unexpanded=before+"<|image_pad|>"+after;write("chat_template.txt",unexpanded.data(),unexpanded.size());return p;
}
} // namespace localfront
