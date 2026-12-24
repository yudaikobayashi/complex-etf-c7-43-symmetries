// bbgpu: ../bbgen.c と同じ区間分枝限定を GPU (Vulkan) で回す。判定は fp32 + 厳密な誤差上界 (LOG.md §2)。
// 使い方 (作業フォルダ = gpu/):
//   bbgpu sincos NSAMP SEED                         sincos の誤差を double と比べる
//   bbgpu classify NAME EQ HALF L JOB MAXBOX         CPU (bbgen の exclude) で DFS した箱を GPU でも判定して一致を調べる
//   bbgpu run NAME EQ HALF L JOBFILE OUTFILE         JOBFILE の job (1 行 1 個, 2 列目以降は無視) を処理, OUTFILE に追記 (再開可能)
//   NAME = build/NAME/eval.spv を使う。EQ = 式ファイル。
// 環境変数: DUTY (0..1, GPU を使う時間の割合, 既定 1), BATCH (1 バッチの job 数, 既定 256), NMAX (1 回の評価の箱数, 既定 2^18),
//   CAP (箱の積み場の容量, 既定 2^24), JOBCAP (job ごとの箱数の上限, 超えたら打ち切り ">=" と記録, 既定 0 = 無制限),
//   TLIMIT (秒, 超えたら現在のバッチを打ち切って終了, 既定 0 = 無制限), TARGETMS (1 回の投入の目標 GPU 時間, 既定 30)
//   作業フォルダに PAUSE ファイルがあれば投入の間で待つ。
#define _USE_MATH_DEFINES
#include <vulkan/vulkan.h>
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <complex>
#include <vector>
#include <string>
#include <set>
#include <random>
#include <chrono>
#include <algorithm>
#include <ctime>
using namespace std;
typedef unsigned int u32; typedef unsigned long long u64; typedef long long i64;
#define VKC(x) do{ VkResult r_=(x); if(r_!=VK_SUCCESS){ fprintf(stderr,"VK error %d at %s:%d\n",(int)r_,__FILE__,__LINE__); exit(5);} }while(0)

// ---------------- Vulkan ----------------
struct Buf { VkBuffer b = VK_NULL_HANDLE; VkDeviceMemory m = VK_NULL_HANDLE; size_t size = 0; void* map = nullptr; };
struct Pipe { VkPipeline p; VkPipelineLayout l; VkDescriptorSetLayout dsl; VkDescriptorSet ds; int push; };
struct VK {
  VkInstance inst; VkPhysicalDevice pd; VkDevice dev; VkQueue q; u32 qf = 0; VkCommandPool pool; VkCommandBuffer cb; VkFence fence;
  VkDescriptorPool dpool; VkQueryPool qp; VkPhysicalDeviceMemoryProperties mp; float tsPeriod = 1;
  void init() {
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion = VK_API_VERSION_1_3; ai.pApplicationName = "bbgpu";
    VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ic.pApplicationInfo = &ai; VKC(vkCreateInstance(&ic, nullptr, &inst));
    u32 n = 0; vkEnumeratePhysicalDevices(inst, &n, nullptr); vector<VkPhysicalDevice> v(n); vkEnumeratePhysicalDevices(inst, &n, v.data());
    pd = VK_NULL_HANDLE;
    for (auto d : v) { VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(d, &p); if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { pd = d; tsPeriod = p.limits.timestampPeriod; fprintf(stderr, "GPU: %s\n", p.deviceName); break; } }
    if (!pd) { fprintf(stderr, "no discrete GPU\n"); exit(5); }
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, nullptr); vector<VkQueueFamilyProperties> qfp(n); vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, qfp.data());
    int best = -1;
    for (u32 i = 0; i < n; i++) if ((qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qfp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) { best = i; break; }
    if (best < 0) for (u32 i = 0; i < n; i++) if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { best = i; break; }
    qf = best; float pr = 0.0f; // 最低のキュー優先度
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qi.queueFamilyIndex = qf; qi.queueCount = 1; qi.pQueuePriorities = &pr;
    VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dc.queueCreateInfoCount = 1; dc.pQueueCreateInfos = &qi;
    VKC(vkCreateDevice(pd, &dc, nullptr, &dev)); vkGetDeviceQueue(dev, qf, 0, &q);
    VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; pc.queueFamilyIndex = qf; pc.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; VKC(vkCreateCommandPool(dev, &pc, nullptr, &pool));
    VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ca.commandPool = pool; ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ca.commandBufferCount = 1; VKC(vkAllocateCommandBuffers(dev, &ca, &cb));
    VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VKC(vkCreateFence(dev, &fc, nullptr, &fence));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64}; VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dp.maxSets = 16; dp.poolSizeCount = 1; dp.pPoolSizes = &ps; VKC(vkCreateDescriptorPool(dev, &dp, nullptr, &dpool));
    VkQueryPoolCreateInfo qpc{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qpc.queryType = VK_QUERY_TYPE_TIMESTAMP; qpc.queryCount = 2; VKC(vkCreateQueryPool(dev, &qpc, nullptr, &qp));
  }
  u32 memType(u32 bits, VkMemoryPropertyFlags want) { for (u32 i = 0; i < mp.memoryTypeCount; i++) if ((bits >> i & 1) && (mp.memoryTypes[i].propertyFlags & want) == want) return i; fprintf(stderr, "no mem type\n"); exit(5); }
  Buf buf(size_t size, bool host) {
    Buf B; B.size = size; if (size == 0) size = 16;
    VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bc.size = size; bc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT; VKC(vkCreateBuffer(dev, &bc, nullptr, &B.b));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, B.b, &mr);
    VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ma.allocationSize = mr.size;
    ma.memoryTypeIndex = host ? memType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) : memType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VKC(vkAllocateMemory(dev, &ma, nullptr, &B.m)); VKC(vkBindBufferMemory(dev, B.b, B.m, 0)); if (host) VKC(vkMapMemory(dev, B.m, 0, VK_WHOLE_SIZE, 0, &B.map)); return B;
  }
  Pipe pipe(const char* path, vector<Buf*> bufs, int push) {
    FILE* f = fopen(path, "rb"); if (!f) { fprintf(stderr, "no %s\n", path); exit(5); }
    vector<char> code; fseek(f, 0, SEEK_END); code.resize(ftell(f)); fseek(f, 0, SEEK_SET); if (fread(code.data(), 1, code.size(), f) != code.size()) exit(5); fclose(f);
    VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; sm.codeSize = code.size(); sm.pCode = (const u32*)code.data(); VkShaderModule mod; VKC(vkCreateShaderModule(dev, &sm, nullptr, &mod));
    int nb = bufs.size(); vector<VkDescriptorSetLayoutBinding> bs(nb); for (int i = 0; i < nb; i++) bs[i] = {(u32)i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    Pipe P; P.push = push;
    VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dl.bindingCount = nb; dl.pBindings = bs.data(); VKC(vkCreateDescriptorSetLayout(dev, &dl, nullptr, &P.dsl));
    VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, (u32)push};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pl.setLayoutCount = 1; pl.pSetLayouts = &P.dsl; pl.pushConstantRangeCount = push ? 1 : 0; pl.pPushConstantRanges = &pr; VKC(vkCreatePipelineLayout(dev, &pl, nullptr, &P.l));
    VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr}; cp.layout = P.l;
    VKC(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cp, nullptr, &P.p)); vkDestroyShaderModule(dev, mod, nullptr);
    VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; da.descriptorPool = dpool; da.descriptorSetCount = 1; da.pSetLayouts = &P.dsl; VKC(vkAllocateDescriptorSets(dev, &da, &P.ds));
    vector<VkDescriptorBufferInfo> bi(nb); vector<VkWriteDescriptorSet> w(nb);
    for (int i = 0; i < nb; i++) { bi[i] = {bufs[i]->b, 0, VK_WHOLE_SIZE}; w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, P.ds, (u32)i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[i], nullptr}; }
    vkUpdateDescriptorSets(dev, w.size(), w.data(), 0, nullptr);
    return P;
  }
  void begin() { vkResetCommandBuffer(cb, 0); VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT; vkBeginCommandBuffer(cb, &bi);
    vkCmdResetQueryPool(cb, qp, 0, 2); barrier(); vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0); }
  double submit() { barrier(); vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1); vkEndCommandBuffer(cb);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb; VKC(vkQueueSubmit(q, 1, &si, fence));
    VKC(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX)); vkResetFences(dev, 1, &fence);
    u64 ts[2]; vkGetQueryPoolResults(dev, qp, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT); return (ts[1] - ts[0]) * tsPeriod * 1e-6; }
  void barrier() { VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr); }
  void bind(Pipe& P, const void* push) { vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P.p); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P.l, 0, 1, &P.ds, 0, nullptr); if (P.push) vkCmdPushConstants(cb, P.l, VK_SHADER_STAGE_COMPUTE_BIT, 0, P.push, push); }
  void dispatch(Pipe& P, const void* push, u32 gx) { bind(P, push); vkCmdDispatch(cb, gx, 1, 1); barrier(); }
  void dispatchInd(Pipe& P, const void* push, Buf& ib, size_t off) { bind(P, push); vkCmdDispatchIndirect(cb, ib.b, off); barrier(); }
  void copy(Buf& s, size_t so, Buf& d, size_t dof, size_t n) { if (!n) return; VkBufferCopy r{so, dof, n}; vkCmdCopyBuffer(cb, s.b, d.b, 1, &r); barrier(); }
  void fill(Buf& d, size_t off, size_t n, u32 v) { if (!n) return; vkCmdFillBuffer(cb, d.b, off, n, v); barrier(); }
};

// ---------------- 式と CPU 版 (../bbgen.c の exclude をそのまま) ----------------
#define MAXV 40
#define MINR 1e-6
#define EPS 1e-9
typedef complex<double> cd;
struct term { int n; int var[4]; int sg[4]; };
struct eqn { int nt; term t[64]; };
static vector<eqn> EQ; static int NE, NV, DD; static double SD;
static void loadEq(const char* fn) {
  FILE* f = fopen(fn, "r"); if (!f) { fprintf(stderr, "no %s\n", fn); exit(2); }
  if (fscanf(f, "%d %d %d", &NV, &NE, &DD) != 3) exit(2);
  SD = sqrt((double)DD); EQ.resize(NE);
  for (int q = 0; q < NE; q++) { if (fscanf(f, "%d", &EQ[q].nt) != 1) exit(2);
    for (int i = 0; i < EQ[q].nt; i++) { term* t = &EQ[q].t[i]; if (fscanf(f, "%d", &t->n) != 1) exit(2);
      for (int j = 0; j < t->n; j++) if (fscanf(f, "%d %d", &t->var[j], &t->sg[j]) != 2) exit(2); } }
  fclose(f);
}
static int exclude_cpu(const double* c, const double* r) {
  const cd I(0, 1);
  for (int q = 0; q < NE; q++) { eqn* e = &EQ[q];
    cd h = 0, g[MAXV]; for (int j = 0; j < NV; j++) g[j] = 0;
    double Rb = 0, S = 0;
    for (int i = 0; i < e->nt; i++) { term* t = &e->t[i]; double phi = 0, w = 0;
      for (int j = 0; j < t->n; j++) { phi += t->sg[j] * c[t->var[j]]; w += r[t->var[j]]; }
      cd z = exp(I * phi); h += z; Rb += w * w / 2; S += w;
      for (int j = 0; j < t->n; j++) g[t->var[j]] += I * (double)t->sg[j] * z; }
    double a = abs(h); cd u = a > 1e-300 ? conj(h) / a : cd(1);
    double sr = 0, si = 0;
    for (int j = 0; j < NV; j++) { cd p = u * g[j]; sr += fabs(p.real()) * r[j]; si += fabs(p.imag()) * r[j]; }
    double lo = a - sr - Rb, hr = a + sr + Rb, hi = sqrt(hr * hr + (si + Rb) * (si + Rb));
    if (a - S > lo) lo = a - S; if (a + S < hi) hi = a + S;
    if (lo > SD + EPS || hi < SD - EPS) return 1;
  }
  return 0;
}
// 2 次の判定の CPU 版 (double, 余裕 1e-9)。同じ変数の出現はまとめる (geneq.py と同じ)。
static int exclude_cpu2(const double* c, const double* r) {
  const cd I(0, 1);
  for (int q = 0; q < NE; q++) { eqn* e = &EQ[q];
    cd h = 0, g[MAXV]; for (int j = 0; j < NV; j++) g[j] = 0;
    double Rb = 0, S = 0; vector<cd> zt; vector<double> wt;
    for (int i = 0; i < e->nt; i++) { term* t = &e->t[i]; int co[MAXV] = {0}; double phi = 0;
      for (int j = 0; j < t->n; j++) { co[t->var[j]] += t->sg[j]; phi += t->sg[j] * c[t->var[j]]; }
      double w = 0; for (int j = 0; j < NV; j++) w += abs(co[j]) * r[j];
      cd z = exp(I * phi); h += z; Rb += w * w / 2; S += w;
      for (int j = 0; j < NV; j++) if (co[j]) g[j] += I * (double)co[j] * z;
      if (w > 0) { zt.push_back(z); wt.push_back(w); } }
    double a = abs(h); bool small = !(a > 1e-6); cd u = small ? cd(1) : conj(h) / a;
    double sr = 0, si = 0;
    for (int j = 0; j < NV; j++) { cd p = u * g[j]; sr += fabs(p.real()) * r[j]; si += fabs(p.imag()) * r[j]; }
    double Qlo = 0, Qhi = 0, Qip = 0, Qim = 0, R3 = 0;
    for (size_t k = 0; k < zt.size(); k++) { cd p = u * zt[k]; double qq = 0.5 * wt[k] * wt[k]; Qlo += max(0.0, p.real()) * qq; Qhi += max(0.0, -p.real()) * qq; Qip += max(0.0, p.imag()) * qq; Qim += max(0.0, -p.imag()) * qq; R3 += qq * wt[k] / 3; }
    double Qm = max(Qip, Qim);
    double loA = small ? -1 : a - sr - Rb, loB = small ? -1 : a - sr - Qlo - R3, lo = max(max(loA, loB), a - S);
    double hrA = a + sr + Rb, hqA = si + Rb + (small ? a : 0), hrB = a + sr + Qhi + R3, hqB = si + Qm + R3 + (small ? a : 0);
    double hi = min(min(sqrt(hrA * hrA + hqA * hqA), sqrt(hrB * hrB + hqB * hqB)), a + S);
    if (lo > SD + EPS || hi < SD - EPS) return 1;
  }
  return 0;
}
// 箱 (整数形式) <-> double
static int BW, NK;
static inline u32 getk(const u32* b, int j) { return (b[NV + j / 6] >> (5 * (j % 6))) & 31u; }
static inline void setk(u32* b, int j, u32 k) { u32 sh = 5 * (j % 6); b[NV + j / 6] = (b[NV + j / 6] & ~(31u << sh)) | (k << sh); }
static void toDouble(const u32* b, double* c, double* r) { for (int j = 0; j < NV; j++) { c[j] = b[j] * (M_PI / 2147483648.0); r[j] = ldexp(M_PI, 1 - (int)getk(b, j)); } }
static void rootBox(u32* b, int half, int L, u64 job, u32 jobslot) {
  for (int w = 0; w < BW; w++) b[w] = 0;
  for (int j = 0; j < NV; j++) { b[j] = 0x80000000u; setk(b, j, 1); }
  if (half) { b[0] = 0x40000000u; setk(b, 0, 2); }
  for (int l = 0; l < L; l++) { int j = l % NV; u32 k = getk(b, j); u32 h = 1u << (31 - k); b[j] = ((job >> l) & 1) ? b[j] + h : b[j] - h; setk(b, j, k + 1); }
  b[NV + NK] = jobslot;
}
static u32 KMIN = 23; // 半幅 2π 2^-k < MINR=1e-6 <=> k >= 23 (bbgen の r < MINR と同じ)。環境変数 KMIN で変更可

// GPU ロック (GPU_RULES.md)。LOCK=0 で取らない (外側のスクリプトが取る場合)
static const char* LOCKDIR = "gpu.lock"; // published copy: relative path
static bool haveLock = false;
static void takeLock(const char* what, int minutes) {
  const char* e = getenv("LOCK"); if (!e || atoi(e) == 0) return; // published copy: the lock (a local convention) is taken only with LOCK=1
  while (!CreateDirectoryA(LOCKDIR, nullptr)) { fprintf(stderr, "GPU lock busy, waiting 30s\n"); Sleep(30000); }
  haveLock = true; string p = string(LOCKDIR) + "/owner.txt"; FILE* f = fopen(p.c_str(), "w");
  time_t t = time(nullptr); char tb[64]; strftime(tb, sizeof tb, "%Y-%m-%d %H:%M:%S", localtime(&t));
  if (f) { fprintf(f, "C7 Z7 区間分枝限定 (R_jordan/d7_symmetry/gpu) %s, 開始 %s, 予定 %d 分, pid %lu\n", what, tb, minutes, GetCurrentProcessId()); fclose(f); }
}
static void dropLock() { if (!haveLock) return; string p = string(LOCKDIR) + "/owner.txt"; DeleteFileA(p.c_str()); RemoveDirectoryA(LOCKDIR); haveLock = false; }
static BOOL WINAPI onCtrl(DWORD) { dropLock(); ExitProcess(130); return TRUE; }
static string arg(int argc, char** argv, int i) { if (i >= argc) { fprintf(stderr, "missing argument %d\n", i); exit(2); } return argv[i]; }
static double envd(const char* n, double d) { const char* s = getenv(n); return s ? atof(s) : d; }

struct GPUState {
  VK vk; Buf S, T, C, J, K, L, O, stg, rb; Pipe pe, pc, pcp; size_t cap, nmax, batch, lcap;
  void init(const string& name, size_t outn) {
    vk.init();
    cap = (size_t)envd("CAP", 1 << 24); nmax = (size_t)envd("NMAX", 1 << 18); batch = (size_t)envd("BATCH", 256); lcap = 4096;
    S = vk.buf(cap * BW * 4, false); T = vk.buf(2 * nmax * BW * 4, false); C = vk.buf(256, false);
    J = vk.buf(max(batch, (size_t)1) * 4, false); K = vk.buf(max(batch, (size_t)1) * 4, false); L = vk.buf(16 + lcap * BW * 4, false);
    O = vk.buf(max(outn, (size_t)16) * 4, false);
    stg = vk.buf(max((size_t)64 << 20, max(outn * 4, batch * BW * 4)), true); rb = vk.buf(max((size_t)16 << 20, max(outn * 4, 256 + batch * 4)), true);
    string sp = "build/" + name + "/eval.spv";
    pe = vk.pipe(sp.c_str(), {&S, &T, &C, &J, &K, &L, &O}, 16);
    pc = vk.pipe("ctl.spv", {&C}, 16);
    pcp = vk.pipe("copy.spv", {&S, &T, &C}, 4);
  }
};

// ---------------- sincos 検査 ----------------
static int cmdSincos(int argc, char** argv) {
  size_t n = atoll(arg(argc, argv, 2).c_str()); u64 seed = atoll(arg(argc, argv, 3).c_str());
  NV = 1; NK = 1; BW = 3;
  GPUState G; G.init("z6d3", 2 * n);
  vector<u32> in(n); mt19937_64 rng(seed);
  for (size_t i = 0; i < n; i++) in[i] = (i < n / 2) ? (u32)rng() : (u32)((u64)i * 0x100000000ull / (n / 2 + 1) * 1 + (i & 255)); // 前半: 乱数, 後半: 等間隔 + 端
  in[0] = 0; in[1] = 0x20000000u; in[2] = 0x1FFFFFFFu; in[3] = 0xE0000000u; in[4] = 0x60000000u; in[5] = 0xFFFFFFFFu;
  memcpy(G.stg.map, in.data(), n * 4);
  G.vk.begin(); G.vk.copy(G.stg, 0, G.S, 0, n * 4);
  u32 push[4] = {2, (u32)n, 0, 0}; G.vk.dispatch(G.pe, push, (n + 255) / 256);
  G.vk.copy(G.O, 0, G.rb, 0, 2 * n * 4); G.vk.submit();
  const u32* o = (const u32*)G.rb.map; double mx = 0, mc = 0, ms = 0; size_t at = 0;
  for (size_t i = 0; i < n; i++) {
    float c, s; memcpy(&c, &o[2 * i], 4); memcpy(&s, &o[2 * i + 1], 4);
    long double th = (long double)in[i] * (2.0L * 3.14159265358979323846264338327950288L / 4294967296.0L);
    long double ec = cosl(th) - c, es = sinl(th) - s; double e = (double)sqrtl(ec * ec + es * es);
    if (e > mx) { mx = e; at = i; } mc = max(mc, (double)fabsl(ec)); ms = max(ms, (double)fabsl(es));
  }
  printf("sincos n=%zu  max|E^-e| = %.3e (= %.2f u, u=2^-23)  max|dcos| %.3e  max|dsin| %.3e  at u=%u\n", n, mx, mx / ldexp(1.0, -23), mc, ms, in[at]);
  printf("bound used: D1 = 40u = %.3e\n", 40 * ldexp(1.0, -23));
  return 0;
}

// ---------------- 判定の一致 ----------------
static int cmdClassify(int argc, char** argv) {
  string name = arg(argc, argv, 2); loadEq(arg(argc, argv, 3).c_str());
  int half = atoi(argv[4]); int L = atoi(argv[5]); u64 job = atoll(argv[6]); size_t maxbox = atoll(argv[7]);
  SetPriorityClass(GetCurrentProcess(), IDLE_PRIORITY_CLASS);
  bool CPU2 = envd("CPU2", 0) != 0; printf("CPU reference: %s\n", CPU2 ? "order-2 (exclude_cpu2)" : "bbgen exclude");
  auto tc0 = chrono::steady_clock::now();
  NK = (NV + 5) / 6; BW = NV + NK + 1;
  // CPU で bbgen と同じ順の DFS。訪れた箱を全部記録 (maxbox まで)
  vector<u32> boxes;
  vector<char> cpuEx;
  vector<u32> st; st.resize(BW); rootBox(st.data(), half, L, job, 0);
  i64 nproc = 0, nleft = 0; bool complete = true;
  double c[MAXV], r[MAXV];
  while (!st.empty()) {
    vector<u32> x(st.end() - BW, st.end()); st.resize(st.size() - BW); nproc++;
    toDouble(x.data(), c, r); int ex = CPU2 ? exclude_cpu2(c, r) : exclude_cpu(c, r);
    if (boxes.size() / BW < maxbox) { boxes.insert(boxes.end(), x.begin(), x.end()); cpuEx.push_back(ex); }
    else { complete = false; break; }
    if (ex) continue;
    int jm = 0; for (int j = 1; j < NV; j++) if (r[j] > r[jm]) jm = j;
    if (r[jm] < MINR) { nleft++; continue; }
    u32 k = getk(x.data(), jm); u32 h = 1u << (31 - k);
    vector<u32> lo = x, hi = x; lo[jm] -= h; hi[jm] += h; setk(lo.data(), jm, k + 1); setk(hi.data(), jm, k + 1);
    st.insert(st.end(), lo.begin(), lo.end()); st.insert(st.end(), hi.begin(), hi.end());
  }
  size_t n = cpuEx.size();
  printf("CPU time %.1fs\n", chrono::duration<double>(chrono::steady_clock::now() - tc0).count());
  printf("CPU: job %llu L %d boxes %lld%s left %lld (recorded %zu)\n", job, L, nproc, complete ? "" : "+ (truncated)", nleft, n);
  takeLock("classify", 2);
  GPUState G; G.init(name, n);
  size_t chunk = min(G.cap, (size_t)(G.stg.size / (BW * 4)));
  vector<char> gpuEx(n);
  for (size_t s0 = 0; s0 < n; s0 += chunk) {
    size_t m = min(chunk, n - s0);
    memcpy(G.stg.map, boxes.data() + s0 * BW, m * BW * 4);
    G.vk.begin(); G.vk.copy(G.stg, 0, G.S, 0, m * BW * 4);
    u32 push[4] = {1, (u32)m, 0, KMIN}; G.vk.dispatch(G.pe, push, (m + 255) / 256);
    G.vk.copy(G.O, 0, G.rb, 0, m * 4); G.vk.submit();
    const u32* o = (const u32*)G.rb.map; for (size_t i = 0; i < m; i++) gpuEx[s0 + i] = o[i] ? 1 : 0;
  }
  i64 both = 0, none = 0, cpuOnly = 0, gpuOnly = 0;
  for (size_t i = 0; i < n; i++) {
    if (cpuEx[i] && gpuEx[i]) both++; else if (!cpuEx[i] && !gpuEx[i]) none++; else if (cpuEx[i]) cpuOnly++;
    else { gpuOnly++; if (gpuOnly <= 10) { toDouble(&boxes[i * BW], c, r); printf("GPU ONLY excluded box %zu:", i); for (int j = 0; j < NV; j++) printf(" %.9f(%g)", c[j], r[j]); printf("\n"); } }
  }
  dropLock();
  printf("compare: n=%zu both-excluded %lld both-kept %lld CPU-only-excluded (GPU safe side) %lld GPU-only-excluded (DANGER) %lld\n", n, both, none, cpuOnly, gpuOnly);
  return gpuOnly ? 1 : 0;
}

// ---------------- 本番 / 実測 ----------------
struct Ctl { u32 top, N, base, cnt, nleft, overflow, iters, totlo, tothi, p9, p10, p11, ev[4], cp[4]; };
static int cmdRun(int argc, char** argv) {
  string name = arg(argc, argv, 2); loadEq(arg(argc, argv, 3).c_str());
  int half = atoi(argv[4]); int L = atoi(argv[5]); string jobfile = arg(argc, argv, 6), outfile = arg(argc, argv, 7);
  NK = (NV + 5) / 6; BW = NV + NK + 1;
  vector<u64> jobs; { FILE* f = fopen(jobfile.c_str(), "r"); if (!f) { fprintf(stderr, "no %s\n", jobfile.c_str()); return 2; } char line[512];
    while (fgets(line, sizeof line, f)) { u64 j; if (sscanf(line, "%llu", &j) == 1) jobs.push_back(j); } fclose(f); }
  set<u64> done; { FILE* f = fopen(outfile.c_str(), "r"); if (f) { char line[1024]; while (fgets(line, sizeof line, f)) { u64 j; if (sscanf(line, "job %llu", &j) == 1) done.insert(j); } fclose(f); } }
  vector<u64> todo; for (u64 j : jobs) if (!done.count(j)) todo.push_back(j);
  fprintf(stderr, "jobs %zu, done %zu, todo %zu\n", jobs.size(), jobs.size() - todo.size(), todo.size());
  if (todo.empty()) return 0;
  KMIN = (u32)envd("KMIN", 23);
  double DUTY = envd("DUTY", 1.0), TLIMIT = envd("TLIMIT", 0), TARGET = envd("TARGETMS", 30); u64 JOBCAP = (u64)envd("JOBCAP", 0);
  takeLock(TLIMIT > 0 ? "run (実測)" : "run (本番)", TLIMIT > 0 ? (int)(TLIMIT / 60) + 1 : (int)envd("PLANMIN", 600));
  GPUState G; G.init(name, 16);
  if (envd("PRIONORMAL", 0) == 0) SetPriorityClass(GetCurrentProcess(), IDLE_PRIORITY_CLASS);
  // ホストのスレッドだけ Idle クラス内の HIGHEST (基本優先度 6 < 通常 8)。CPU が Idle ジョブで埋まると GPU への投入が止まるため (2026-12-24 統括)。HOSTPRIO=0 で無効。
  if (envd("HOSTPRIO", 1) != 0) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  u64 ncb = 0; double tsub = 0;
  auto t0 = chrono::steady_clock::now(); double gpuTot = 0; u64 boxTot = 0; int K = 4; bool stopAll = false;
  for (size_t b0 = 0; b0 < todo.size() && !stopAll; b0 += G.batch) {
    size_t nb = min(G.batch, todo.size() - b0);
    vector<u32> rb(nb * BW);
    for (size_t i = 0; i < nb; i++) rootBox(&rb[i * BW], half, L, todo[b0 + i], (u32)i);
    memcpy(G.stg.map, rb.data(), nb * BW * 4);
    Ctl c0{}; c0.top = nb; memcpy((char*)G.stg.map + nb * BW * 4, &c0, sizeof c0);
    vector<u64> cnt(nb, 0); vector<u32> killed(nb, 0); bool killDirty = false;
    G.vk.begin(); G.vk.copy(G.stg, 0, G.S, 0, nb * BW * 4); G.vk.copy(G.stg, nb * BW * 4, G.C, 0, sizeof c0);
    G.vk.fill(G.J, 0, nb * 4, 0); G.vk.fill(G.K, 0, nb * 4, 0); G.vk.fill(G.L, 0, 16, 0); G.vk.submit();
    Ctl cs{}; bool ok = true; double bt0 = gpuTot;
    while (true) {
      while (GetFileAttributesA("PAUSE") != INVALID_FILE_ATTRIBUTES) Sleep(5000);
      G.vk.begin();
      if (killDirty) { memcpy(G.stg.map, killed.data(), nb * 4); G.vk.copy(G.stg, 0, G.K, 0, nb * 4); killDirty = false; }
      for (int it = 0; it < K; it++) {
        u32 p0[4] = {0, (u32)G.nmax, (u32)G.cap, (u32)BW}; G.vk.dispatch(G.pc, p0, 1);
        u32 pe[4] = {0, 0, (u32)G.lcap, KMIN}; G.vk.dispatchInd(G.pe, pe, G.C, 48);
        u32 p1[4] = {1, (u32)G.nmax, (u32)G.cap, (u32)BW}; G.vk.dispatch(G.pc, p1, 1);
        u32 pcp[1] = {(u32)BW}; G.vk.dispatchInd(G.pcp, pcp, G.C, 64);
      }
      G.vk.copy(G.C, 0, G.rb, 0, sizeof(Ctl)); G.vk.copy(G.J, 0, G.rb, 256, nb * 4); G.vk.fill(G.J, 0, nb * 4, 0);
      auto ts0 = chrono::steady_clock::now(); double gt = G.vk.submit(); gpuTot += gt / 1000; ncb++;
      tsub += chrono::duration<double>(chrono::steady_clock::now() - ts0).count();
      memcpy(&cs, G.rb.map, sizeof cs); const u32* jc = (const u32*)((char*)G.rb.map + 256);
      for (size_t i = 0; i < nb; i++) { cnt[i] += jc[i]; boxTot += jc[i];
        if (JOBCAP && !killed[i] && cnt[i] >= JOBCAP) { killed[i] = 1; killDirty = true; } }
      if (cs.overflow) { fprintf(stderr, "OVERFLOW (stack full) in batch at %zu; rerun with larger CAP or smaller NMAX/BATCH\n", b0); ok = false; stopAll = true; break; }
      if (cs.top == 0) break;
      if (gt > 0.001) K = max(1, min(min(4096, 2 * K), (int)(K * TARGET / gt)));
      if (DUTY > 0 && DUTY < 1) Sleep((DWORD)(gt * (1.0 / DUTY - 1.0)));
      double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
      if (TLIMIT > 0 && el > TLIMIT) { ok = false; stopAll = true; fprintf(stderr, "TLIMIT reached; batch at %zu not recorded (top=%u)\n", b0, cs.top); break; }
    }
    if (!ok) {
      // 打ち切ったバッチ: 部分的な箱数を下限として標準エラーに出す (OUTFILE には書かない)
      for (size_t i = 0; i < nb; i++) fprintf(stderr, "partial job %llu boxes>= %llu\n", todo[b0 + i], cnt[i]);
      break;
    }
    // 残った箱
    u32 lc; G.vk.begin(); G.vk.copy(G.L, 0, G.rb, 0, 16 + G.lcap * BW * 4); G.vk.submit(); memcpy(&lc, G.rb.map, 4);
    vector<u32> lb((size_t)min(lc, (u32)G.lcap) * BW); memcpy(lb.data(), (char*)G.rb.map + 16, lb.size() * 4);
    vector<u64> nleft(nb, 0); for (size_t i = 0; i < lb.size() / BW; i++) nleft[lb[i * BW + NV + NK]]++;
    FILE* f = fopen(outfile.c_str(), "a");
    for (size_t i = 0; i < nb; i++) fprintf(f, "job %llu L %d boxes %s%llu left %llu\n", todo[b0 + i], L, killed[i] ? ">=" : "", cnt[i], nleft[i]);
    for (size_t i = 0; i < min(lb.size() / BW, (size_t)20); i++) { double c[MAXV], r[MAXV]; toDouble(&lb[i * BW], c, r); fprintf(f, "LEFT job %llu", todo[b0 + lb[i * BW + NV + NK]]); for (int j = 0; j < NV; j++) fprintf(f, " %.10f", c[j]); fprintf(f, "\n"); }
    { // 残った箱のまとまり (中心を 1e-2 rad で丸めて同じものをまとめる)
      vector<pair<vector<int>, int>> cl;
      for (size_t i = 0; i < lb.size() / BW; i++) { double c[MAXV], r[MAXV]; toDouble(&lb[i * BW], c, r); vector<int> key(NV); for (int j = 0; j < NV; j++) key[j] = (int)lround(c[j] * 100);
        bool found = false; for (auto& p : cl) { bool same = true; for (int j = 0; j < NV; j++) if (abs(p.first[j] - key[j]) > 2) same = false; if (same) { p.second++; found = true; break; } } if (!found) cl.push_back({key, 1}); }
      for (auto& p : cl) { fprintf(f, "CLUSTER %d boxes near", p.second); for (int j = 0; j < NV; j++) fprintf(f, " %.2f(=2pi*%.3f/7)", p.first[j] / 100.0, p.first[j] / 100.0 / (2 * M_PI) * 7); fprintf(f, "\n"); }
    }
    if (lc > G.lcap) fprintf(f, "LEFT overflow: %u boxes left in batch (only %zu listed)\n", lc, G.lcap);
    fclose(f);
    double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "batch %zu-%zu done: gpu %.2fs (this batch %.2fs), boxes %llu, %.3e boxes/s(gpu), wall %.1fs, K=%d\n", b0, b0 + nb, gpuTot, gpuTot - bt0, boxTot, boxTot / max(gpuTot, 1e-9), el, K);
  }
  dropLock();
  double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
  fprintf(stderr, "command buffers %llu, time in submit+wait %.2fs\n", ncb, tsub);
  fprintf(stderr, "TOTAL boxes %llu gpu %.2fs wall %.2fs rate(gpu) %.3e/s rate(wall) %.3e/s\n", boxTot, gpuTot, el, boxTot / max(gpuTot, 1e-9), boxTot / max(el, 1e-9));
  return stopAll ? 3 : 0;
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: see header\n"); return 2; }
  string m = argv[1];
  atexit(dropLock); SetConsoleCtrlHandler(onCtrl, TRUE);
  if (m == "sincos") return cmdSincos(argc, argv);
  if (m == "classify") return cmdClassify(argc, argv);
  if (m == "run") return cmdRun(argc, argv);
  fprintf(stderr, "unknown mode\n"); return 2;
}
