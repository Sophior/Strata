#include "strata/kernels/cvec.hpp"
#include <cassert>
using namespace strata::kernels;
int main() {
    std::string err;
    std::vector<float> d(48*2560), s(48);
    for(int l=4;l<=44;++l){d[l*2560]=1;s[l]=1;}
    assert(!cvec().loaded());
    assert(!cvec_upload({},s,0,4,44,2560,4,err));
    assert(cvec_upload(d,s,0,4,44,2560,4,err));
    assert(cvec_enabled());
    for(int l=0;l<48;++l)assert(cvec().covers(l)==(l>=4 && l<=44));
    const float *dir,*scale; const int *on;
    assert(cvec_tables(&dir,&scale,&on) && *on==1 && dir[4*2560]==1 && scale[44]==1);
    assert(reinterpret_cast<uintptr_t>(on)%16384==0);
    cvec_set_enabled(false); assert(!*on && !cvec_enabled());
    cvec_set_enabled(true); assert(*on && cvec_enabled());
}
