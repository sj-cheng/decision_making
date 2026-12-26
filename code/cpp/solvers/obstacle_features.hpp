#pragma once
#include "../problems/example8.hpp"
// For each live pair: range, near-contact features and visibility.
// The last 24 inputs alone depend on the rectangle geometry.
inline Eigen::VectorXf leaf_features(Problem *problem,const Eigen::VectorXf& s,int mover){
 auto* p=dynamic_cast<Example8*>(problem);
 if(!p)throw std::runtime_error("requires Example8");
 Eigen::VectorXf x=Eigen::VectorXf::Zero(72);
 x.head(29)=s.head(29);x.head(8)/=10.f;x(8)/=80.f;
 x(29)=mover>=2;x(30)=1.f-x(8);x(31)=std::sqrt(std::max(0.f,x(30)));
 for(int k=0;k<4;k++){
  if(s(9+k)<.5f){x.segment(2*k,2).setZero();continue;}
  Eigen::Vector2f z=s.segment<2>(2*k);
  float best=1e5f;
  for(const auto& box:p->m_obstacles){
   Eigen::Vector2f v=z.cwiseMax(box.col(0)).cwiseMin(box.col(1))-z;
   if(v.squaredNorm()<best){best=v.squaredNorm();x.segment<2>(48+4*k)=v/10.f;}
  }
  x(50+4*k)=std::min(std::sqrt(best)/5.f,1.f);
  x(51+4*k)=std::max(0.f,1.f-std::sqrt(best));
 }
 for(int i=0;i<2;i++)for(int j=2;j<4;j++){
  if(s(9+i)<.5f||s(9+j)<.5f)continue;
  int a=i*2+j-2,b=32+4*a;
  Eigen::Vector2f z=s.segment<2>(2*i),v=s.segment<2>(2*j)-z;
  float d=v.norm();x(b)=1;x(b+1)=d/20.f;
  x(b+2)=1.f/std::max(d,1.f);x(b+3)=std::max(0.f,2.f-d);
  for(const auto& box:p->m_obstacles){
   float lo=0,hi=1;
   for(int u=0;u<2;u++){
    if(std::abs(v(u))<1e-7f){if(z(u)<box(u,0)||z(u)>box(u,1))hi=-1;continue;}
    float l=(box(u,0)-z(u))/v(u),h=(box(u,1)-z(u))/v(u);
    lo=std::max(lo,std::min(l,h));hi=std::min(hi,std::max(l,h));
   }
   if(hi>=lo){x(64+2*a)=1;x(65+2*a)+=hi-lo;}
  }
 }
 return x;
}
