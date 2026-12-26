#pragma once
#include "obstacle_features.hpp"
#include <map>
#include <limits>
#include "solver.hpp"
#include "swarm_tree.hpp"

// Instantiate the author's search template on the Example8 task.
class SwarmSolver : public Solver {
public:
 using Vec=Eigen::VectorXf;
 struct Reward {
  float first=0,second=0;
  void operator+=(const Reward& r){first+=r.first;second+=r.second;}
  void add(const Vec& x){first+=.5f*(x(0)+x(1));second+=.5f*(x(2)+x(3));}
 };
 struct State {
  enum class Turn {Attackers,Defenders};
  Turn turn=Turn::Defenders;
  Vec x;
  Reward returns;
  int depth=0;
  bool isApprox(const State& o)const{
   if(turn!=o.turn || x.segment(9,4)!=o.x.segment(9,4))return false;
   for(int i=0;i<4;i++)if((x.segment(2*i,2)-o.x.segment(2*i,2)).squaredNorm()>=1e-6f)return false;
   return true;
  }
 };
 struct Policy {float weight() const{return 1.f;}};
 struct Value {};
 Solver_Settings settings;
 Problem* p;
 void set_params(Solver_Settings& s,std::vector<Policy_Network_Wrapper>& a, Value_Network_Wrapper& v) override {
  settings=s;m_policy_network_wrappers=a;m_value_network_wrapper=v;
 }
 bool isTerminal(const State& s){return s.depth>=settings.search_depth || p->is_terminal(s.x);}
 float rewardToFloat(const State& s,const Reward& r){return s.turn==State::Turn::Attackers?r.first:r.second;}
 float estimateValue(const State&,const Value&,bool){throw std::logic_error("beta1 must be zero");}
 Vec sampleAction(const State& s,const Policy&,const Policy&,bool deterministic,float beta){
  Vec a=p->sample_action(g_gen);
  int team=s.turn==State::Turn::Attackers?0:1;
  if(beta<0)beta=settings.beta_policy;
  for(int i=0;i<4;++i){
   if(i/2!=team||!p->is_active(s.x,i)){a.segment(2*i,2).setZero();continue;}
   if(beta>=1.f||std::uniform_real_distribution<float>(0,1)(g_gen)<beta){
    auto* net=m_policy_network_wrappers[i].policy_network;
    auto enc=p->policy_encoding(s.x,i);
    if(deterministic){
     auto pred=net->m_phi.eval(enc);
     for(int k=0;k<2;++k)a(2*i+k)=std::tanh(pred(k)); // symmetric unit action limits
    }else a.segment(2*i,2)=net->eval(p,enc,i,g_gen);
   }
  }
  return a;
 }
 bool step(const State& s,const Vec& a,State& n){
  n.x=p->step(s.x,a,p->m_timestep);
  n.depth=s.depth+1;n.turn=s.turn==State::Turn::Attackers?State::Turn::Defenders:State::Turn::Attackers;
  n.returns=s.returns;
  n.returns.add(p->normalized_reward_from_next(s.x,a,n.x));
  return true; // collisions are penalized terminal transitions in Example8
 }
 Reward rollout(const State& s,const Policy&,const Policy&,const Value&,bool,float beta3){
  State cur=s;
  if(isTerminal(s))return cur.returns;
  if(std::uniform_real_distribution<float>(0,1)(g_gen)<beta3){
   Eigen::VectorXf enc;
   if(m_value_network_wrapper.value_network->m_phi.sizeIn()==72)enc=leaf_features(p,cur.x,cur.turn==State::Turn::Attackers?0:2);
   else enc=p->value_encoding(cur.x);
   cur.returns.add(m_value_network_wrapper.value_network->eval(p,enc,g_gen));
   return cur.returns;
  }
  p->set_rollout_mode(true);
  while(!isTerminal(cur)){
   Vec a=p->sample_rollout_action(cur.x,g_gen);
   int team=cur.turn==State::Turn::Attackers?0:1;
   for(int i=0;i<4;i++)if(i/2!=team||!p->is_active(cur.x,i))a.segment(2*i,2).setZero();
   State next;step(cur,a,next);cur=std::move(next);
  }
  p->set_rollout_mode(false);return cur.returns;
 }
 Solver_Result search(Problem* problem,Vec root,int turn)override{
  p=problem;
  if(p->m_gamma!=1.f)throw std::logic_error("requires unit discount");
  State s;s.turn=turn<2?State::Turn::Attackers:State::Turn::Defenders;s.x=root;
  using Tree=libMultiRobotPlanning::MonteCarloTreeSearch<State,Vec,Reward,SwarmSolver,Policy,Value>;
  Tree tree(*this,g_gen,settings.num_simulations,settings.C_exp,settings.C_pw,settings.alpha_pw,0.f,settings.beta_value);
  Solver_Result res;
  res.success=tree.search(s,Policy{},std::vector<Policy>(1),Value{},res.best_action);
  res.num_visits=tree.rootNodeNumVisits();
  auto stats=tree.valuePerAction();
  res.child_distribution.resize(stats.size(),9);
  for(size_t i=0;i<stats.size();++i){
   res.child_distribution.row(i).head(8)=stats[i].first.transpose();
   res.child_distribution(i,8)=std::round(stats[i].second*res.num_visits);
  }
  return res;
 }
};
