/*
*Copyright (c) 2024, Alibaba Group;
*Licensed under the Apache License, Version 2.0 (the "License");
*you may not use this file except in compliance with the License.
*You may obtain a copy of the License at

*   http://www.apache.org/licenses/LICENSE-2.0

*Unless required by applicable law or agreed to in writing, software
*distributed under the License is distributed on an "AS IS" BASIS,
*WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
*See the License for the specific language governing permissions and
*limitations under the License.
*/

#include "AstraSimNetwork.h"

#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

#include <ns3/core-module.h>
#ifdef NS3_MTP
#include <ns3/mtp-interface.h>
#endif
#ifdef NS3_MPI
#include <mpi.h>
#include "ns3/mpi-interface.h"
#endif

#include "astra-sim/system/RecvPacketEventHadndlerData.hh"
#include "astra-sim/system/Sys.hh"
#include "SimCCL/mock/MockNcclLog.h"
#include "entry.h"

#define RESULT_PATH "./ncclFlowModel_"

using namespace std;
using namespace ns3;

extern uint32_t node_num, switch_num, link_num, trace_num, nvswitch_num, gpus_per_server;
extern GPUType gpu_type;
extern std::vector<int> NVswitchs;
extern std::atomic<bool> waiting_sim_finish;


ASTRASimNetwork::ASTRASimNetwork(const int rank, const int npu_offset) : AstraNetworkAPI(rank) {
  this->npu_offset = npu_offset;
}

ASTRASimNetwork::~ASTRASimNetwork() {}

int ASTRASimNetwork::sim_comm_size(AstraSim::sim_comm comm, int *size) {
  return 0;
}

int ASTRASimNetwork::sim_finish() {
  {
    #ifdef NS3_MTP
    MtpInterface::CriticalSection cs;
    #endif
    for (auto it = nodeHash.begin(); it != nodeHash.end(); ++it) {
      pair<int, int> p = it->first;
      if (p.second == 0) {
        std::cout << "sim_finish on sent, " << " Thread id: " << pthread_self() << std::endl;
        cout << "All data sent from node " << p.first << " is " << it->second
             << "\n";
      } else {
        std::cout << "sim_finish on received, " << " Thread id: " << pthread_self() << std::endl;
        cout << "All data received by node " << p.first << " is " << it->second
             << "\n";
      }
    }
    std::cout << "Waiting for any pending message..." << std::endl;
  }
  waiting_sim_finish = true;
  Simulator::Schedule(Time(0), &check_sim_finish);
  return 0;
}

double ASTRASimNetwork::sim_time_resolution() {
  return 0;
}

int ASTRASimNetwork::sim_init(AstraSim::AstraMemoryAPI *MEM) {
  return 0;
}

AstraSim::timespec_t ASTRASimNetwork::sim_get_time() {
  AstraSim::timespec_t timeSpec;
  timeSpec.time_val = Simulator::Now().GetNanoSeconds();
  timeSpec.time_res = AstraSim::NS;
  return timeSpec;
}

void ASTRASimNetwork::sim_schedule(AstraSim::timespec_t delta, void (*fun_ptr)(void* fun_arg), void* fun_arg) {
  Simulator::Schedule(NanoSeconds(delta.time_val), fun_ptr, fun_arg);
}

int ASTRASimNetwork::sim_send(
    void *buffer,
    uint64_t message_size,
    int type,
    int dst,
    /**
     * This field is used to uniquely identify a flow at the network frontend layer. Once a flow is received, the tag is
     * used to associate it with the correct event handler, and this is triggered with its arguments (which include the
     * flow id).
     * TODO: there is no reason for not using directly the flow_id as tag instead of creating a new value.
     */
    int tag,
    [[maybe_unused]] AstraSim::sim_request* request,
    void (*msg_handler)(void* fun_arg),
    void* fun_arg) {
  dst += npu_offset;
  const auto ehd = static_cast<AstraSim::SendPacketEventHandlerData*>(fun_arg);
  MockNcclLog* NcclLog = MockNcclLog::getInstance();
  NcclLog->writeLog(
      NcclLogLevel::DEBUG,
      "[Send event registration] dst %d sim_send on rank %d tag %u channel id %d (flow_id %u)",
      dst, rank, tag, ehd->channel_id, ehd->flow_id);

  constexpr int pg = 3, dport = 100;

  // send_lat bucketing: select latency based on (algorithm, protocol) from NCCL v2.30 tuning.
  // Formula: send_lat_ns = (baseLatencies[algo][proto] + hwLatencies[hw][algo][proto]) * 1000
  // Source: nccl-2.30/src/graph/tuning.cc L150-174
  // Table value 0 = unsupported (algo, proto) combo → use default fallback.
  // NVLINK table: for same-node (intra-node) communication
  static const int send_lat_table_nvlink[7][3] = {
    /* Tree:       baseLat(6.8,14,8.4)+hwLat(0.6,1.25,4) */  {7400, 15250, 12400},
    /* Ring:       baseLat(6.6,14,8.4)+hwLat(0.6,1.9,3.4) */  {7200, 15900, 11800},
    /* CollNetDir: baseLat(0)+hwLat(0,0,3.7)              */  {0, 0, 3700},
    /* CollNetChn: baseLat(0)+hwLat(0,0,2.8)              */  {0, 0, 2800},
    /* NVLS:       baseLat(0)+hwLat(0,0,25)               */  {0, 0, 25000},
    /* NVLS_TREE:  baseLat(0)+hwLat(0,0,25)               */  {0, 0, 25000},
    /* PAT:        baseLat(8)+hwLat(0,0,4), Simple-only   */  {0, 0, 12000},
  };
  // NET table: for cross-node (inter-node) communication
  static const int send_lat_table_net[7][3] = {
    /* Tree:       baseLat(6.8,14,8.4)+hwLat_NET(5,8.5,14)   */  {11800, 22500, 22400},
    /* Ring:       baseLat(6.6,14,8.4)+hwLat_NET(2.7,4,14)    */  {9300, 18000, 22400},
    /* CollNetDir: baseLat(0)+hwLat_NET(0,0,31)               */  {0, 0, 31000},
    /* CollNetChn: baseLat(0)+hwLat_NET(0,0,30)               */  {0, 0, 30000},
    /* NVLS:       baseLat(0)+hwLat_NET(0,0,18)               */  {0, 0, 18000},
    /* NVLS_TREE:  baseLat(0)+hwLat_NET(0,0,20.9)             */  {0, 0, 20900},
    /* PAT:        baseLat(8)+hwLat_NET(0,0,14), Simple-only  */  {0, 0, 22000},
  };

  int send_lat = 6000;
  const int algo = ehd->algorithm;
  const int proto = ehd->protocol;
  if (algo >= 0 && algo < 7 && proto >= 0 && proto < 3 && gpus_per_server > 0) {
    const bool same_node = (rank / gpus_per_server) == (dst / gpus_per_server);
    const auto& table = same_node ? send_lat_table_nvlink : send_lat_table_net;
    if (table[algo][proto] > 0) {
      send_lat = table[algo][proto];
    }
  }
  // AS_SEND_LAT env var overrides everything (highest priority, for A/B experiments)
  if (const char* send_lat_env = std::getenv("AS_SEND_LAT")) {
    try {
      send_lat = std::stoi(send_lat_env);
    } catch (const std::invalid_argument&) {
      NcclLog->writeLog(NcclLogLevel::ERROR, "send_lat set error");
      exit(-1);
    }
  }

  if (message_size == 0) {
    message_size = 1;
  }

  // Create a MsgEvent instance and register callback function.
  auto send_event = MsgEvent(rank, dst, 0, message_size, msg_handler, fun_arg);
  {
    #ifdef NS3_MTP
    MtpInterface::CriticalSection cs;
    #endif
    sentHash[MsgEventKey{tag, {send_event.src, send_event.dst}}] = send_event;
  }

  // Create (or reuse) one or more QPs for this flow
  const uint16_t qps_per_flow = qps_for_flow(send_event.src, dst);
  std::vector<Ptr<RdmaClient>> clients =
      get_clients(rank, dst, pg, dport, ehd->channel_id, send_lat, ehd->nvls_on, qps_per_flow);

  // Schedule the flow within the ns3 simulator
  const uint64_t base_size = message_size / qps_per_flow;
  const uint64_t last_size = base_size + message_size % qps_per_flow;
  MeasCollFlow* meas = nullptr;
  std::tuple<int, int, int, int> meas_key;
  if (ehd->owner != nullptr && !meas_coll_flows.empty()) {
    #ifdef NS3_MTP
    MtpInterface::CriticalSection cs;
    #endif
    meas_key = std::make_tuple(rank, dst, ehd->channel_id, ehd->owner->stream_num);
    auto it = meas_coll_flows.find(meas_key);
    if (it != meas_coll_flows.end() && it->second.qp_pkts.size() == qps_per_flow) {
      meas = &it->second;
    }
  }
  for (int qp_index = 0; qp_index < qps_per_flow; qp_index++) {
    uint64_t size = qp_index == qps_per_flow - 1 ? last_size : base_size;
    MeasMsgInfo mi;
    if (meas != nullptr) {
      if (meas->pushed == 0) {
        meas->qp_flow[qp_index] = meas_next_flow_id++;
      }
      mi.flow = meas->qp_flow[qp_index];
      mi.flow_pkts = meas->qp_pkts[qp_index];
      mi.first = meas->pushed == 0;
      mi.last = meas->pushed + 1 == meas->messages;
    }
    uint32_t port = clients[qp_index]->GetSourcePort();

    NcclLog->writeLog(
        NcclLogLevel::DEBUG,
        "[SendFlow Event] %d -> %d on ch %d, port %u, flow_id %d, NVLink %d, size %llu, tick %ld",
        rank, dst, ehd->channel_id, port, ehd->flow_id, tag, ehd->nvls_on, size, AstraSim::Sys::boostedTick());

    {
      #ifdef NS3_MTP
      MtpInterface::CriticalSection cs;
      #endif
      waiting_to_sent_callback[FlowIdKey{ehd->flow_id, {send_event.src, send_event.dst}}]++;
      waiting_to_notify_receiver[FlowIdKey{ehd->flow_id, {send_event.src, send_event.dst}}]++;
      waiting_to_message_finish[FlowIdKey{ehd->flow_id, {send_event.src, send_event.dst}}]++;
    }

    Simulator::ScheduleWithContext(
        n.Get(rank)->GetId(), Time(send_lat + 1), push_msg_to_client, clients[qp_index], size, ehd->flow_id, tag,
        mi);
  }
  if (meas != nullptr) {
    #ifdef NS3_MTP
    MtpInterface::CriticalSection cs;
    #endif
    if (++meas->pushed == meas->messages) {
      meas_coll_flows.erase(meas_key);
    }
  }
  flow_input.idx++;

  return 0;
}

void ASTRASimNetwork::sim_flow_announce(
    int dst,
    int channel_id,
    int collective_id,
    const std::vector<uint64_t>& message_sizes) {
  if (!ActiveMeasurement::Get().IsSs() || message_sizes.empty()) {
    return;
  }
  dst += npu_offset;
  if (rank / gpus_per_server == dst / gpus_per_server) {
    return;
  }
  const uint16_t qps = qps_for_flow(rank, dst);
  MeasCollFlow f;
  f.qp_pkts.assign(qps, 0);
  f.qp_flow.assign(qps, 0);
  f.messages = message_sizes.size();
  for (uint64_t m : message_sizes) {
    if (m == 0) {
      m = 1;
    }
    const uint64_t base = m / qps, last = base + m % qps;
    for (uint16_t q = 0; q < qps; q++) {
      const uint64_t sz = q == qps - 1 ? last : base;
      f.qp_pkts[q] += sz == 0 ? 0 : (sz + packet_payload_size - 1) / packet_payload_size;
    }
  }
  #ifdef NS3_MTP
  MtpInterface::CriticalSection cs;
  #endif
  meas_coll_flows[std::make_tuple(int(rank), dst, channel_id, collective_id)] = f;
}

int ASTRASimNetwork::sim_recv(
    void* buffer,
    const uint64_t message_size,
    int type,
    int src,
    int tag,
    [[maybe_unused]] AstraSim::sim_request* request,
    void (*msg_handler)(void* fun_arg),
    void* fun_arg) {
  #ifdef NS3_MTP
  MtpInterface::ExplicitCriticalSection ecs;
  #endif
  MockNcclLog* NcclLog = MockNcclLog::getInstance();
  src += npu_offset;
  auto recv_event = MsgEvent(src, rank, 1, message_size, msg_handler, fun_arg);
  const auto ehd = static_cast<AstraSim::RecvPacketEventHadndlerData*>(recv_event.fun_arg);
  NcclLog->writeLog(
      NcclLogLevel::DEBUG,
      "[Receive event registration] src %d sim_recv on rank %d tag %u channel id %d (flow_id %u)",
      src, rank, tag, ehd->channel_id, ehd->flow_id);

  if (recvHash.find(MsgEventKey{tag, {recv_event.src, recv_event.dst}}) != recvHash.end()) {
    // 1) ns3 has already received some message before sim_recv is called.
    const uint64_t already_received_size = recvHash[MsgEventKey{tag, {recv_event.src, recv_event.dst}}];
    if (already_received_size == message_size) {
      // 1.1) The received message size is the same as what we expect. Exit.
      recvHash.erase(MsgEventKey{tag, {recv_event.src, recv_event.dst}});
      #ifdef NS3_MTP
      ecs.ExitSection();
      #endif
      NcclLog->writeLog(
          NcclLogLevel::DEBUG,
          " [Message arrived early, skip registering] recvHash already had the expected bytes for src %d, dst %d,"
          " tag %u; directly invoke handler: t.count %llu, tag %u, flow_id %d",
          recv_event.src, recv_event.dst, tag, message_size, ehd->flow_id);
      recv_event.callHandler();
      goto sim_recv_end_section;
    } else if (already_received_size > message_size) {
      // 1.2) The node received more than expected. Do trigger the callback handler for this message,
      //      for the Sys layer to call sim_recv for more messages.
      //      but also wait for the Sys layer to call sim_recv for more messages.
      recvHash[MsgEventKey{tag, {recv_event.src, recv_event.dst}}] = already_received_size - message_size;
      #ifdef NS3_MTP
      ecs.ExitSection();
      #endif
      NcclLog->writeLog(
          NcclLogLevel::DEBUG,
          " [Message arrived early (more left), skip registering] recvHash had more bytes (%u) than expected for "
          "src %d, dst %d, tag %u, directly invoke handler for them: t.count %llu, tag %u, flow_id %d",
          already_received_size, recv_event.src, recv_event.dst, tag, message_size, ehd->flow_id);
      recv_event.callHandler();
      goto sim_recv_end_section;
    } else {
      // 1.3) The node received less than what we expected.
      //      Reduce the number of bytes we are waiting to receive and store the callback.
      recvHash.erase(MsgEventKey{tag, {recv_event.src, recv_event.dst}});
      recv_event.remaining_bytes -= already_received_size;
      expeRecvHash[MsgEventKey{tag, {recv_event.src, recv_event.dst}}] = recv_event;
      NcclLog->writeLog(
          NcclLogLevel::DEBUG,
          " [Message arrived early (not enough), registering partial] recvHash had less bytes (%u) than expected"
          " for src %d, dest %d, tag %u; register the difference in expeRecvHash: t.count: %llu, flow_id %d",
          recv_event.src, recv_event.dst, tag, recv_event.remaining_bytes, ehd->flow_id);
    }
  } else {
    // 2) ns3 has not yet received anything.
    if (expeRecvHash.find(MsgEventKey{tag, {recv_event.src, recv_event.dst}}) == expeRecvHash.end()) {
      // 2.1) We have not been expecting anything so far.
      expeRecvHash[MsgEventKey{tag, {recv_event.src, recv_event.dst}}] = recv_event;
      NcclLog->writeLog(
          NcclLogLevel::DEBUG,
          " [Message not arrived yet, registering] recvHash had no entry for src %d, dst %d, tag %u; register the"
          " message in expeRecvHash: t.count %llu, flow_id %d",
          recv_event.src, recv_event.dst, tag, message_size, ehd->flow_id);
    } else {
      // 2.2) We have already been expecting something. Increment the number of bytes we are waiting to receive.
      const uint64_t c = expeRecvHash[MsgEventKey{tag, {recv_event.src, recv_event.dst}}].remaining_bytes;
      NcclLog->writeLog(
          NcclLogLevel::DEBUG,
          " [Message not arrived yet, re-registering] recvHash had no entry for src %d, dst %d, tag %u, but we "
          "were already waiting %u bytes for it; updating the entry in expeRecvHash with %u additional bytes: "
          "flow_id %d", recv_event.src, recv_event.dst, tag, c, message_size, ehd->flow_id);
      expeRecvHash[MsgEventKey{tag, {recv_event.src, recv_event.dst}}].remaining_bytes += message_size;
    }
  }
  #ifdef NS3_MTP
  ecs.ExitSection();
  #endif

sim_recv_end_section:
  return 0;
}

struct user_param {
  int thread;
  string workload;
  string network_topo;
  string network_conf;
  string system_conf;
  string run_name;
  user_param() {
    thread = 1;
    workload = "";
    network_topo = "";
    network_conf = "";
    system_conf = "astra-sim-alibabacloud/inputs/system/default.txt";
    run_name = "";
  };
  ~user_param(){};
};

static int user_param_prase(const int argc, char* argv[], user_param* user_param) {
  int opt;
  while ((opt = getopt(argc, argv, "ht:w:g:s:n:r:c:")) != -1) {
    switch (opt) {
    case 'h':
      std::cout<<"-t    number of threads,default 1"<<std::endl;
      std::cout<<"-w    workloads default none "<<std::endl;
      std::cout<<"-n    network topo"<<std::endl;
      std::cout<<"-c    network conf"<<std::endl;
      std::cout<<"-s    system conf"<<std::endl;
      std::cout<<"-r    run name"<<std::endl;
      return 1;
    case 't':
      user_param->thread = stoi(optarg);
      break;
    case 'w':
      user_param->workload = optarg;
      break;
    case 'n':
      user_param->network_topo = optarg;
      break;
    case 'c':
      user_param->network_conf = optarg;
      break;
    case 's':
      user_param->system_conf = optarg;
      break;
    case 'r':
      user_param->run_name = optarg;
      break;
    default:
      std::cerr<<"-h    help message"<<std::endl;
      return 1;
    }
  }
  return 0 ;
}

int main(const int argc, char* argv[]) {
  user_param user_param;
  if(user_param_prase(argc, argv, &user_param)) {
    return 0;
  }
  MockNcclLog::set_log_name("SimAI" + (user_param.run_name.empty() ? "" : "." + user_param.run_name) +".log");
  MockNcclLog* NcclLog = MockNcclLog::getInstance();
  NcclLog->writeLog(NcclLogLevel::INFO," init SimAI.log ");
  #ifdef NS3_MTP
  MtpInterface::Enable(user_param.thread);
  if (user_param.thread == 1) {
    GlobalValue::Bind("PartitionSchedulingMethod", StringValue ("ByPendingEventCount"));
  }
  #endif

  setup_ns3_simulation(user_param.network_topo, user_param.network_conf, user_param.run_name);
  int nodes_num = node_num - switch_num;
  int gpu_num = node_num - nvswitch_num - switch_num;

  std::map<int, int> node2nvswitch; 
  for (int i = 0; i < gpu_num; ++ i) {
    node2nvswitch[i] = gpu_num + i / gpus_per_server;
  }
  for (int i = gpu_num; i < gpu_num + nvswitch_num; ++ i) {
    node2nvswitch[i] = i;
    NVswitchs.push_back(i);
  } 

  LogComponentEnable("OnOffApplication", LOG_LEVEL_INFO);
  LogComponentEnable("PacketSink", LOG_LEVEL_INFO);
  LogComponentEnable("GENERIC_SIMULATION", LOG_LEVEL_INFO);

  std::vector<ASTRASimNetwork*> networks(nodes_num, nullptr);
  std::vector<AstraSim::Sys*> systems(nodes_num, nullptr);

  for (int j = 0; j < nodes_num; j++) {
    networks[j] = new ASTRASimNetwork(j ,0);
    systems[j] = new AstraSim::Sys(
        user_param.system_conf,
        networks[j],
        nullptr,
        j,
        0,
        1,
        {nodes_num},
        {1},
        "",
        user_param.workload,
        1,
        1,
        1,
        1,
        0,
        RESULT_PATH,
        user_param.run_name,
        false,
        gpu_type,
        {gpu_num},
        NVswitchs,
        gpus_per_server
    );
    systems[j]->nvswitch_id = node2nvswitch[j];
    systems[j]->num_gpus = nodes_num - nvswitch_num;
  }
  for (int i = 0; i < nodes_num; i++) {
    systems[i]->workload->fire();
  }
  std::cout << "simulator run " << std::endl;
  Simulator::Stop(Seconds(2000000000));
  Simulator::Run();
  ActiveMeasurement::Get().Finish();
  Simulator::Destroy();
  if (expected_flow_hit_tracking) {
    DumpExpectedFlowHits();
  }
  // Self-gated on telemetry_flow_index, independent of the oracle flag above.
  DumpTelemetryStats();
  DumpTelemetrySwitchCounters();

  #ifdef NS3_MPI
  MpiInterface::Disable();
  #endif
  return 0;
}
