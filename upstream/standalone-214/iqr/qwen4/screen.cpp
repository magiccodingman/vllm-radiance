#include "quant_fixture.h"
#include <dlfcn.h>
#include <fstream>
#include <iostream>
using namespace qfix;
int main() {
    const auto *plugin = quantizer("gptq");
    if (!plugin) return 1;
    int gpu=0, ready=0;
    for(auto &p:reg().plugins()) {
        auto fn=(RadQuantDevicesFn)dlsym(p.handle,"rad_quant_devices");
        if(fn && fn(&gpu,1)==RAD_OK) ++ready;
    }
    if(ready!=1) return 2;
    std::string src,key,dst,format;
    double gain;
    while(std::cin >> src >> key >> dst >> format >> gain) {
        bool up=key.find("gate_up")!=std::string::npos;
        int rows=up?1024:2048, cols=up?2048:512;
        std::vector<float> w(rows*cols);
        std::ifstream f(src,std::ios::binary);
        if(!f.read((char*)w.data(),w.size()*4)||f.peek()!=EOF) return 3;
        Opts o;
        if(format=="w4nl"){
            o.s("table","w4nl").i("group",64).s("scale","fp8_e4m3").s("scale2","f32")
             .s("block2","*x*").f("scale2_value",0.0001220703125).s("transform","fwht128")
             .s("rule","search").i("cd",3).s("calib","/screen/cal");
        }else{
            o.s("codes",format.c_str()).i("tcq",16).s("tcq_code","mad").i("tcq_rows",128)
             .s("block","1x*").s("scale","f32").s("transform","fwht128")
             .f("tcq_gain",gain).f("damp",0.01).s("calib","/screen/cal").i("tcq_order",1);
        }
        auto q=quantise(plugin,o,key.c_str(),rows,cols,w);
        if(q.status!=RAD_OK){ std::cerr<<"failed "<<dst<<" "<<q.status<<"\n";return 4; }
        auto out=decode(q,rows,cols);
        if(out.size()!=w.size()) return 5;
        size_t bytes=0;for(auto &p:q.planes)bytes+=p.size();
        std::ofstream file(dst,std::ios::binary);
        file.write((char*)out.data(),out.size()*4);file.close();if(!file) return 6;
        std::cout<<dst<<" "<<bytes<<std::endl;
    }
    return std::cin.eof()?0:7;
}
