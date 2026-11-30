/**
 * Geometry profile `nvidia-blackwell` (**generated — do not edit by hand**).
 *
 * A static table of tile geometries for the adapter match: vendor nvidia, architecture blackwell.
 * The runtime only selects the table by the adapter's match; nothing is measured at run time.
 * To change a value, take a sweep with the workbench's `geometry-sweep` entry and regenerate the
 * table with `node tools/geometry-profiles/generate.ts nvidia-blackwell --records=<path>[,<path>…]`.
 * The GEMV choices of linear (`linearGemv`) come from records of the `gemv-sweep` entry
 * (`--gemv-records=<path>,<path>[,…]`).
 *
 * Derived in this generation: the GEMV choices of linear (GEMV sweep records).
 *
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json (sha256 d5b1e89bc5bd3736b12b056b84ce0d044a14864c853e4cc43ed7146a0a58b957, 2026-11-18T03:12:41.307Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 3e17aef4915cd86bf70a4be46a57e7d83529e3f2 (dirty)
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-48-09.json (sha256 2442d08ec2c2f5a8fdab92bc7eeab07183c6733b0db1afbeb2dfdd5e085368aa, 2026-11-18T03:48:20.090Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 7834560b50cc76b7d47e2ae91ad4b25642b200f6
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T11-42-50.json (sha256 a1d20b372b9bf1617fdf3d4d9f5e104f9ae1b254fb2dc6a1e3c7154a350040b0, 2026-11-18T11:43:00.512Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T11-45-01.json (sha256 0fc89d3cd53ac01a4ef071846d63a893a5e0412ff98256222ef4bbd87d0236e0, 2026-11-18T11:45:11.863Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T11-47-49.json (sha256 0cfd66100be4375e2959e56af550c1ea02a15856623f2775ccb1de25c48bba42, 2026-11-18T11:47:58.934Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T11-50-33.json (sha256 520dc241e6f44b0aa851ecbe30bc8c345056df999de8da7f751aceb5eb712955, 2026-11-18T11:50:43.452Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T11-53-26.json (sha256 e23386896fade0498dbddcc25d0a80ca6a8319735445ea25fc67979f470f269c, 2026-11-18T11:53:36.238Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T11-56-37.json (sha256 da3378db31659a3d34f7e2c5db6ae24120b4a5abae66b75ceb1dde8f19d12f7f, 2026-11-18T11:56:46.999Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-05-42.json (sha256 602db3c39a37380d552c74e63621aece2ec8871607b898bc8139d88cb9b52295, 2026-11-18T12:05:52.524Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-15-56.json (sha256 bf89ba71fbeda791713b3cb0c5c0f34b0a6332afcce4f3e38a0bf03830ee8906, 2026-11-18T12:16:05.831Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-17-52.json (sha256 94f22c57906678d14ca5058bc72b9513e9759b1e073d0fa95a9b18087a00b1ac, 2026-11-18T12:18:02.079Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-18-51.json (sha256 dcc0ae4fad8d81e4e5c41b1f1d59382c440f912c150a02ca74177f5d6977ff03, 2026-11-18T12:19:01.093Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-22-44.json (sha256 d9af91db173ee40edec1a0a1cd60cf550990e20525b317f1ea89b17eab436286, 2026-11-18T12:22:54.271Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-24-34.json (sha256 cc0d14893ac824aa3aa6e45559d524fd27f5aa35e1eed63e5246f97742a516c0, 2026-11-18T12:24:44.107Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-26-18.json (sha256 96ab86a0ce5447de2de3cab5367ea02e7391aa18b444959bbb1be28aba6832c9, 2026-11-18T12:26:28.310Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-26-51.json (sha256 4d610552af744b78f441b4d4844da6235484cdbabd786d6c6ad58cad9fba1ccd, 2026-11-18T12:27:01.149Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-27-31.json (sha256 e08ac27f1aec427a1bb5f86e4e559287b54e61e8b8391c53d1de74cdadb10cc5, 2026-11-18T12:27:41.555Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-28-16.json (sha256 c9ede9ecdb7b793258b971c781be3758b3e6a5157c32b10925da878acef828ea, 2026-11-18T12:28:26.772Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-32-24.json (sha256 e62addccc27ea0a2025f29519bc4d4223f0f1fd3a8d51275df549f8d60904c61, 2026-11-18T12:32:33.886Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-35-02.json (sha256 bdcc497e29acd6987f2f734879ea84ccc8e4f69c9d4cd638e5d20139518e7083, 2026-11-18T12:35:11.843Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-37-46.json (sha256 9c0bb33946fc6c367459ff590513152ced15185484af71b0102d7f7d81e25932, 2026-11-18T12:37:56.596Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-39-39.json (sha256 3311051b968a0bcb2e96b571162946321fa1a483ed0edeebc419d754f21656f7, 2026-11-18T12:39:48.916Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-41-45.json (sha256 afb97fb05fb1158db55b1ff08107c633936bceef5f4f83429621200ba5652a92, 2026-11-18T12:41:55.441Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-41-55.json (sha256 85909421065f582604c0b80bdd67663cd7d774650ac1e155d117b0ca519eed2b, 2026-11-18T12:42:05.104Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-42-47.json (sha256 7c7e38b61816f7c336f538ad84ac878e957f9c26cee95bf094f6934d14a86c7a, 2026-11-18T12:42:57.675Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-43-49.json (sha256 dc73d1b41dbcc91db97473eacfcab1db1ce9eae6a9cd735f923fd521f2419dfd, 2026-11-18T12:43:59.659Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-44-14.json (sha256 d1e13ae48b4955fac327eb187947698136334e31147021e1b33819910e8d2861, 2026-11-18T12:44:24.495Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-44-42.json (sha256 f06eb322647a8db2cc4c76cb44c3370951db4c413f07bb20bad7b46f2e75ca4f, 2026-11-18T12:44:52.107Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-45-28.json (sha256 5b8191e8ca4b5c2fb0aa1c0a7dc006ca9274a7ec77a03f03d71dfc53f321630e, 2026-11-18T12:45:38.127Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-46-22.json (sha256 30a2cae07b49cb5a798406d2b5bcc9c566985b9a49069f5f2c5997cc1cff0847, 2026-11-18T12:46:32.115Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-47-31.json (sha256 a5c3752eefd2522cb785d82719ca2a9a3c11a2ebc9bfee7809ab877897f49283, 2026-11-18T12:47:41.602Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-48-24.json (sha256 ee9f05a86e1b751be0be393ccd61d7805b880e4948b8cdf7f344fd7c05289847, 2026-11-18T12:48:33.862Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-49-11.json (sha256 4c8d488efe4c19e445562d481a8ec2de736c2a08fd02e75b5f5ed81039b8a4e4, 2026-11-18T12:49:21.226Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-50-06.json (sha256 928569242db42b3aed1e3a26679f7d3d25364044ca199b7853f58aa35868f8dc, 2026-11-18T12:50:15.881Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json (sha256 f0d908cdf62da18703eb6bc93c684078d27b0d4bae9d0e3867dec30e33d269b2, 2026-11-18T12:58:13.613Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-07-53.json (sha256 973c8fa08b3d007baf631395bc708c9fccb3714b5530f45f727ef5ecb9a26da9, 2026-11-18T13:08:03.426Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-09-44.json (sha256 a001e5a58075a2973e4e65ace1d52cc14eece17fec8f102ee451b84fb2ae0f57, 2026-11-18T13:09:54.671Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-11-18.json (sha256 017f438ce7197ac45822a8d64a13176e97ee81033e9fab3e93ecb95de1f26a7a, 2026-11-18T13:11:27.919Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-13-17.json (sha256 92e5076e29b813959b33ae39f6b84aa0b996551bd073979d76fce860134a8b7a, 2026-11-18T13:13:27.165Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-15-28.json (sha256 11890400fe7f56918ebf9ba7a99d05514763591bad057b8760f9544612f2fdb1, 2026-11-18T13:15:38.368Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-18-15.json (sha256 749d2c8d647056bdc9f266ecb75c08fc983317ac180dcea016eb6b798652492e, 2026-11-18T13:18:24.985Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-20-58.json (sha256 b7a4fd6a0a4a23a09c84e981d9262746eb6738d357fc0f6e85c8ee03e0e3e96a, 2026-11-18T13:21:08.586Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-23-51.json (sha256 45b46ed317f6878f8fc48ab7cb3c48efdaea425a7be3e4eff01bdcedb22b4be9, 2026-11-18T13:24:01.715Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-27-03.json (sha256 d9552a6bae23a5a49d509b45c096c155529bdad73d63b83bd57a297e0f089dbd, 2026-11-18T13:27:13.229Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-36-08.json (sha256 b0682f5eb9d54d8574a57a337e3cc248d008f8158f475fede2e26dca3f16fd37, 2026-11-18T13:36:18.456Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-46-21.json (sha256 309bfcaef21652d3bff22d0e9f653d94f3ef034fbd8ad178aca8a3abc8df99aa, 2026-11-18T13:46:31.538Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-48-21.json (sha256 e74eb7045aad3aed9f9c905b73fcff6d98e51b044108ec10486b781266617458, 2026-11-18T13:48:31.196Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-49-22.json (sha256 d526085434a651c9a30f16424b7f0f6cca520f728ec34cc1ae923f8fcb571fdb, 2026-11-18T13:49:32.200Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-53-17.json (sha256 cef65e5da5abdd3157be092e9c3626f58ab193c0340a7d678b576437d53a586c, 2026-11-18T13:53:26.808Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-55-08.json (sha256 7a37d285d156c856f9b090a57e9b23301b16b59bea8d145dd9831c70eefaf05f, 2026-11-18T13:55:17.939Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-56-53.json (sha256 da9e0f0bf43b62c6120d66a3084a841912b377ee732a484f513a67d5d5abe928, 2026-11-18T13:57:03.328Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-57-26.json (sha256 e9b733d3ffa23911ff8c3f79fc46b3eb78c171e5d9a18670edcc1f96b49218ff, 2026-11-18T13:57:36.088Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-58-06.json (sha256 2734ea3076154bdacc600ea25853bb43d45d79c349e566d1e8856c13a21759ba, 2026-11-18T13:58:16.009Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-58-51.json (sha256 8ac70ca88767b6687834fb9f7d6c7fa7920accf21610c63f8855456bbd223309, 2026-11-18T13:59:01.315Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-02-58.json (sha256 a491dd0358675cc6c13fe333d163447c5b894c0d4bbf8d9de631cb8af581f142, 2026-11-18T14:03:08.610Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-05-36.json (sha256 a7aa3a0a0a0f1aca0ebf043fbcc9779d5396a63ba6d7c7824b233bf104f81bdd, 2026-11-18T14:05:46.384Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-08-21.json (sha256 58f95ed81ec704d4132e5db7685fa34707e9348134ce729f894471347364511d, 2026-11-18T14:08:31.647Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-10-13.json (sha256 11c0ef38f03c8b91aa749e02eb1156856330cf055b09e52c8a7667a55da88011, 2026-11-18T14:10:23.206Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-12-19.json (sha256 f0004588141e562414a4f1ca967f6a9b6fb15752250c92ee6d82c8181c002c35, 2026-11-18T14:12:29.391Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-12-29.json (sha256 54b70497a87c2079cc3794aebce939cb08b45e9fa94f60d6cd152255880da2fa, 2026-11-18T14:12:39.262Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-13-22.json (sha256 0303b9a16dc4b0689f68ad76759b74e8a808293e517ae16ae6648a67ca5f6932, 2026-11-18T14:13:32.113Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-14-24.json (sha256 656eac0f7053c8328203b979635d24e8ee0a05958c88df8557d89866a7a78c88, 2026-11-18T14:14:33.893Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-14-48.json (sha256 e24c99d996f7f0488658d88c87861db61b3df8b57594f690fe1c20a72590df14, 2026-11-18T14:14:58.657Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-15-16.json (sha256 44126de8e978912ebced335878083c0538318a26213cd85131596290950957b1, 2026-11-18T14:15:26.126Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-16-03.json (sha256 ac151958249627a8844c24bd9532d490c500ffdba05a66ecffadf82a48219fd6, 2026-11-18T14:16:13.476Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-16-59.json (sha256 64c44f9c4ad0d039413859ffe2be6c739f51467c8597159be12d2fc34aee9f6c, 2026-11-18T14:17:08.721Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-18-10.json (sha256 d92322d1b32d0ad4929b3187eb46263127248e74d7a2cbc9517f88850e37db2b, 2026-11-18T14:18:20.372Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-19-03.json (sha256 d76560b261793b6a7f33b037b796526b1d442d8676f168f53e46bf2cd7a07e98, 2026-11-18T14:19:13.097Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-19-50.json (sha256 9534cdc85929c4253fd0a5ddbea99b0b8380f6017ee3618ae05022844866ce81, 2026-11-18T14:20:00.590Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-20-45.json (sha256 8b595f8043bbc5a0ff76a7911da85e5c165fc16d6b7df528f133f0f00bb770e9, 2026-11-18T14:20:55.320Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-28-44.json (sha256 b931aff5dc38b3c0b4d02fecd72c1692a9386a8b29bc1d32819050cdf5c739ed, 2026-11-18T14:28:53.871Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-39-19.json (sha256 094fd64b2cd00c8ceffa242dc4ca6b8ca350b38513221a3fbe67329a2698ab0d, 2026-11-18T14:39:29.511Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-41-11.json (sha256 3b7c0f7b90d3bd9dd45e72b585526a49a10a8645be19e19a133bf56a328e4513, 2026-11-18T14:41:21.118Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-42-44.json (sha256 16081777d39506ca2c2ddf28b949642c640dfce7c40f704edab4d3cd6426da25, 2026-11-18T14:42:54.524Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 72f2ada9186d7613faafd8c99d36d04197e8a110
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T16-31-11.json (sha256 bf562c417200b6cd03c78c3a2bf4c547d71af019a1c8f538e8c4b2caacbee00d, 2026-11-18T16:31:21.502Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 2fcacc4ea7daeb591de977b97f54570d45bb3fc2
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T16-35-04.json (sha256 272b702bfa42f7496a1884bc2a0c3ec7c89c22bfd6d0bbb0bbf75f0e815bac9d, 2026-11-18T16:35:14.423Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 2fcacc4ea7daeb591de977b97f54570d45bb3fc2
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T16-38-00.json (sha256 d141b659a8fc91fe683cfedd8f6dfa7239aa69257242d0e41f37923f20436aa8, 2026-11-18T16:38:10.246Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 2fcacc4ea7daeb591de977b97f54570d45bb3fc2
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T16-38-10.json (sha256 65cc04617b771212586355439b4fcc5d1eed468d2d093b515d6bea5e885a0c13, 2026-11-18T16:38:19.845Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 2fcacc4ea7daeb591de977b97f54570d45bb3fc2
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T16-38-19.json (sha256 860278dd26b516b51316b053ea34f4592d2f913a6e4fd2be9ec50c782b90a8c8, 2026-11-18T16:38:29.433Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 2fcacc4ea7daeb591de977b97f54570d45bb3fc2
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T16-42-14.json (sha256 6ee03e1f25e045cbfc464d0bd125084b7e6a06fc6f53108805c8a429a3b25a3c, 2026-11-18T16:42:24.158Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 2fcacc4ea7daeb591de977b97f54570d45bb3fc2
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T16-45-10.json (sha256 edaf5804a0c667b9b4b94436d818e1323541b096575fa9043174c4880fb66e96, 2026-11-18T16:45:19.589Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 2fcacc4ea7daeb591de977b97f54570d45bb3fc2
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T16-45-19.json (sha256 08921950d39fd7db30accbe0e1d328c27ebdfdd5aa79b857fc009ab660ce89c8, 2026-11-18T16:45:29.220Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout 2fcacc4ea7daeb591de977b97f54570d45bb3fc2
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-19T12-43-27.json (sha256 5c60bd5cc3cdf6dd840124d4b67d4b34e4b5144131252924fc858e352c817c96, 2026-11-19T12:43:38.554Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout b527f471d990d0f5b216b8aba20f2888749e86cd
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-19T12-55-39.json (sha256 b00068bca97ea06d133efb75f9b394ff7383d1163a5a696873fadd46369438e7, 2026-11-19T12:55:49.990Z)
 *   workbench; Chrome 157 on Windows; backend d3d12 (declared); timestamps not quantised; checkout b527f471d990d0f5b216b8aba20f2888749e86cd
 * - outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json (sha256 a0d4fb7fd6505be545439018651b9bb9460115109991a7c87da949db5f6f37f3, 2026-11-27T18:37:33.969Z)
 *   workbench; Chrome 158 on Windows; backend not recorded; timestamps not quantised; checkout ff2498c5b796b2d1c2780fab9b43bded4d8f6f86
 *
 * Carried over from the registered table at commit 8c9364d8481f83e45f18cc29d813ffd3350d1841: gemm, attention, conv2d, i8a8-linear, i8a8-attention, i8a8-conv3d.
 * Their adoption lines are in `git show 8c9364d8481f83e45f18cc29d813ffd3350d1841:packages/runtime/src/kernels/geometry-profiles/nvidia-blackwell.ts`.
 *
 * GEMV choices, one steady record: a record is steady when 20 or more of its groups have a
 * baseline spread and at most 20 % of those spread beyond ×1.050. A shape a steady record
 * measured is decided by the steady records: at one row a candidate qualifies when its check held
 * (identical class: the baseline's words; reorder class: inside the band) and its time beats the
 * default's choice in the same group by at least ×1.065 × its gap × the reference's gap (a gap: the
 * second-smallest round ÷ the smallest) in every steady record that times it — a group with a pass
 * under 20 ms, or whose reference re-timed after the rounds departs beyond that bar, is no
 * evidence —; a parallel row's kernel at 4 and 8 rows has a time in those records and is slower than
 * the default's choice in none, and a row block is taken only where it beats the row's own kernel
 * by the bar at one row count and is slower at none. Among those, the largest gain; a choice the
 * table already held stays unless a challenger beats it by the bar in the same group.
 * Any other shape, two records: a candidate replaces the default profile's choice only when it is
 * at least ×1.100 faster than that choice in every record, with its check held in every one
 * (the parallel rows also measured at every row count of the parallel range and not slower at
 * any); among those, the one whose smallest gain is largest. The choice's time is its fastest over
 * the records, and only when a second record repeats it within ×1.100. Shared sequential keys whose
 * cases disagree keep their choice, and so do the rows with packed activations.
 *
 * - linearGemv (the GEMV choices of linear), from 85 GEMV sweep records (the rule of one steady record at the margin ×1.065):
 *   - [1] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json (2026-11-18T03:12:41.307Z, set full): 198 groups — 198 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 50 at reorder; 0 rows of current groups not current; steady (0 of 198 groups beyond ×1.050, 0.0 %): read by the rule of one steady record
 *   - [2] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-48-09.json (2026-11-18T03:48:20.090Z, set full): 198 groups — 198 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 50 at reorder; 0 rows of current groups not current; steady (0 of 198 groups beyond ×1.050, 0.0 %): read by the rule of one steady record
 *   - [3] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T11-42-50.json (2026-11-18T11:43:00.512Z, set full): 7 groups — 7 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (7 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [4] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T11-45-01.json (2026-11-18T11:45:11.863Z, set full): 7 groups — 7 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (7 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [5] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T11-47-49.json (2026-11-18T11:47:58.934Z, set full): 9 groups — 9 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (9 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [6] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T11-50-33.json (2026-11-18T11:50:43.452Z, set full): 9 groups — 9 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (9 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [7] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T11-53-26.json (2026-11-18T11:53:36.238Z, set full): 9 groups — 9 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (9 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [8] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T11-56-37.json (2026-11-18T11:56:46.999Z, set full): 9 groups — 9 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (9 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [9] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-05-42.json (2026-11-18T12:05:52.524Z, set full): 31 groups — 31 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; steady (0 of 31 groups beyond ×1.050, 0.0 %): read by the rule of one steady record
 *   - [10] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-15-56.json (2026-11-18T12:16:05.831Z, set full): 31 groups — 31 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; steady (0 of 31 groups beyond ×1.050, 0.0 %): read by the rule of one steady record
 *   - [11] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-17-52.json (2026-11-18T12:18:02.079Z, set full): 4 groups — 4 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (4 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [12] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-18-51.json (2026-11-18T12:19:01.093Z, set full): 2 groups — 2 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (2 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [13] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-22-44.json (2026-11-18T12:22:54.271Z, set full): 7 groups — 7 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (7 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [14] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-24-34.json (2026-11-18T12:24:44.107Z, set full): 5 groups — 5 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (5 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [15] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-26-18.json (2026-11-18T12:26:28.310Z, set full): 4 groups — 4 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (4 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [16] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-26-51.json (2026-11-18T12:27:01.149Z, set full): 2 groups — 2 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (2 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [17] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-27-31.json (2026-11-18T12:27:41.555Z, set full): 2 groups — 2 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (2 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [18] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-28-16.json (2026-11-18T12:28:26.772Z, set full): 2 groups — 2 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (2 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [19] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-32-24.json (2026-11-18T12:32:33.886Z, set full): 12 groups — 12 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (12 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [20] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-35-02.json (2026-11-18T12:35:11.843Z, set full): 7 groups — 7 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (7 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [21] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-37-46.json (2026-11-18T12:37:56.596Z, set full): 7 groups — 7 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (7 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [22] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-39-39.json (2026-11-18T12:39:48.916Z, set full): 5 groups — 5 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (5 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [23] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-41-45.json (2026-11-18T12:41:55.441Z, set full): 5 groups — 5 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (5 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [24] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-41-55.json (2026-11-18T12:42:05.104Z, set full): 1 groups — 1 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (1 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [25] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-42-47.json (2026-11-18T12:42:57.675Z, set full): 4 groups — 4 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (4 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [26] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-43-49.json (2026-11-18T12:43:59.659Z, set full): 4 groups — 4 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (4 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [27] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-44-14.json (2026-11-18T12:44:24.495Z, set full): 2 groups — 2 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (2 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [28] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-44-42.json (2026-11-18T12:44:52.107Z, set full): 2 groups — 2 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (2 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [29] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-45-28.json (2026-11-18T12:45:38.127Z, set full): 2 groups — 2 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (2 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [30] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-46-22.json (2026-11-18T12:46:32.115Z, set full): 2 groups — 2 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (2 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [31] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-47-31.json (2026-11-18T12:47:41.602Z, set full): 2 groups — 2 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (2 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [32] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-48-24.json (2026-11-18T12:48:33.862Z, set full): 3 groups — 3 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (3 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [33] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-49-11.json (2026-11-18T12:49:21.226Z, set full): 3 groups — 3 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (3 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [34] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-50-06.json (2026-11-18T12:50:15.881Z, set full): 3 groups — 3 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (3 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [35] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json (2026-11-18T12:58:13.613Z, set full): 23 groups — 23 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; steady (3 of 23 groups beyond ×1.050, 13.0 %): read by the rule of one steady record
 *   - [36] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-07-53.json (2026-11-18T13:08:03.426Z, set full): 46 groups — 46 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; steady (0 of 46 groups beyond ×1.050, 0.0 %): read by the rule of one steady record
 *   - [37] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-09-44.json (2026-11-18T13:09:54.671Z, set full): 2 groups — 2 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (2 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [38] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-11-18.json (2026-11-18T13:11:27.919Z, set full): 4 groups — 4 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (4 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [39] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-13-17.json (2026-11-18T13:13:27.165Z, set full): 7 groups — 7 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (7 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [40] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-15-28.json (2026-11-18T13:15:38.368Z, set full): 7 groups — 7 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (7 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [41] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-18-15.json (2026-11-18T13:18:24.985Z, set full): 9 groups — 9 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (9 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [42] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-20-58.json (2026-11-18T13:21:08.586Z, set full): 9 groups — 9 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (9 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [43] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-23-51.json (2026-11-18T13:24:01.715Z, set full): 9 groups — 9 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (9 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [44] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-27-03.json (2026-11-18T13:27:13.229Z, set full): 9 groups — 9 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (9 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [45] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-36-08.json (2026-11-18T13:36:18.456Z, set full): 31 groups — 31 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; steady (0 of 31 groups beyond ×1.050, 0.0 %): read by the rule of one steady record
 *   - [46] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-46-21.json (2026-11-18T13:46:31.538Z, set full): 31 groups — 31 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; steady (0 of 31 groups beyond ×1.050, 0.0 %): read by the rule of one steady record
 *   - [47] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-48-21.json (2026-11-18T13:48:31.196Z, set full): 4 groups — 4 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (4 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [48] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-49-22.json (2026-11-18T13:49:32.200Z, set full): 2 groups — 2 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (2 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [49] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-53-17.json (2026-11-18T13:53:26.808Z, set full): 7 groups — 7 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (7 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [50] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-55-08.json (2026-11-18T13:55:17.939Z, set full): 5 groups — 5 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (5 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [51] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-56-53.json (2026-11-18T13:57:03.328Z, set full): 4 groups — 4 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (4 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [52] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-57-26.json (2026-11-18T13:57:36.088Z, set full): 2 groups — 2 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (2 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [53] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-58-06.json (2026-11-18T13:58:16.009Z, set full): 2 groups — 2 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (2 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [54] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-58-51.json (2026-11-18T13:59:01.315Z, set full): 2 groups — 2 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (2 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [55] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-02-58.json (2026-11-18T14:03:08.610Z, set full): 12 groups — 12 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (12 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [56] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-05-36.json (2026-11-18T14:05:46.384Z, set full): 7 groups — 7 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (7 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [57] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-08-21.json (2026-11-18T14:08:31.647Z, set full): 7 groups — 7 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (7 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [58] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-10-13.json (2026-11-18T14:10:23.206Z, set full): 5 groups — 5 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (5 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [59] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-12-19.json (2026-11-18T14:12:29.391Z, set full): 5 groups — 5 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (5 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [60] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-12-29.json (2026-11-18T14:12:39.262Z, set full): 1 groups — 1 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (1 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [61] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-13-22.json (2026-11-18T14:13:32.113Z, set full): 4 groups — 4 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (4 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [62] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-14-24.json (2026-11-18T14:14:33.893Z, set full): 4 groups — 4 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (4 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [63] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-14-48.json (2026-11-18T14:14:58.657Z, set full): 2 groups — 2 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (2 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [64] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-15-16.json (2026-11-18T14:15:26.126Z, set full): 2 groups — 2 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (2 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [65] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-16-03.json (2026-11-18T14:16:13.476Z, set full): 2 groups — 2 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (2 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [66] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-16-59.json (2026-11-18T14:17:08.721Z, set full): 2 groups — 2 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (2 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [67] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-18-10.json (2026-11-18T14:18:20.372Z, set full): 2 groups — 2 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (2 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [68] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-19-03.json (2026-11-18T14:19:13.097Z, set full): 3 groups — 3 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (3 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [69] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-19-50.json (2026-11-18T14:20:00.590Z, set full): 3 groups — 3 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (3 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [70] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-20-45.json (2026-11-18T14:20:55.320Z, set full): 3 groups — 3 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (3 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [71] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-28-44.json (2026-11-18T14:28:53.871Z, set full): 23 groups — 23 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; steady (2 of 23 groups beyond ×1.050, 8.7 %): read by the rule of one steady record
 *   - [72] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-39-19.json (2026-11-18T14:39:29.511Z, set full): 46 groups — 46 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; steady (7 of 46 groups beyond ×1.050, 15.2 %): read by the rule of one steady record
 *   - [73] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-41-11.json (2026-11-18T14:41:21.118Z, set full): 2 groups — 2 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (2 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [74] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-42-44.json (2026-11-18T14:42:54.524Z, set full): 4 groups — 4 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (4 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [75] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T16-31-11.json (2026-11-18T16:31:21.502Z, set full): 1 groups — 1 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (1 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [76] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T16-35-04.json (2026-11-18T16:35:14.423Z, set full): 11 groups — 11 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (11 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [77] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T16-38-00.json (2026-11-18T16:38:10.246Z, set full): 10 groups — 10 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (10 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [78] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T16-38-10.json (2026-11-18T16:38:19.845Z, set full): 1 groups — 1 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (1 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [79] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T16-38-19.json (2026-11-18T16:38:29.433Z, set full): 1 groups — 1 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (1 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [80] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T16-42-14.json (2026-11-18T16:42:24.158Z, set full): 11 groups — 11 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (11 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [81] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T16-45-10.json (2026-11-18T16:45:19.589Z, set full): 10 groups — 10 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (10 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [82] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T16-45-19.json (2026-11-18T16:45:29.220Z, set full): 1 groups — 1 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; no class (1 groups with a baseline spread, fewer than 20): read by the rule of two records
 *   - [83] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-19T12-43-27.json (2026-11-19T12:43:38.554Z, set full): 75 groups — 75 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; steady (1 of 75 groups beyond ×1.050, 1.3 %): read by the rule of one steady record
 *   - [84] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-19T12-55-39.json (2026-11-19T12:55:49.990Z, set full): 75 groups — 75 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; steady (0 of 75 groups beyond ×1.050, 0.0 %): read by the rule of one steady record
 *   - [85] outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json (2026-11-27T18:37:33.969Z, set explore): 348 groups — 348 current, 0 not current (their case is not the current one); of the current, 0 without a usable reference at exact and 0 at reorder; 0 rows of current groups not current; steady (3 of 348 groups beyond ×1.050, 0.9 %): read by the rule of one steady record
 * - identical class (sequential.shapes, M = 1): 0 adopted, 100 kept
 *   - i4 n8960 k1536 (case i4g32-n8960-k1536): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c32u4: ×0.922 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.067 (break-even ×0.920))); c32u8: ×1.085 [1], ×1.090 [2], ×1.095 [85]; break-even ×1.083 [1], ×1.087 [2], ×1.089 [85]
 *   - i4 n2048 k1536 (cases i4g32-n2048-k1536, i4g512-n2048-k1536): one steady record: keeps c32u4 (the cases that share the key disagree, so the table's choice stays (i4g32-n2048-k1536 c32u8; i4g512-n2048-k1536 c16u8))
 *   - i4 n256 k1536 (cases i4g32-n256-k1536, i4g512-n256-k1536): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c16u8: ×0.997 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.996))); c32u8: ×1.102 [1] i4g32-n256-k1536, ×1.106 [2] i4g32-n256-k1536, ×1.100 [85] i4g32-n256-k1536, ×1.095 [1] i4g512-n256-k1536, ×1.098 [2] i4g512-n256-k1536, ×1.099 [85] i4g512-n256-k1536; break-even ×1.101 [1], ×1.105 [2], ×1.099 [85], ×1.095 [1], ×1.098 [2], ×1.098 [85]
 *   - i4 n1536 k2048 (cases i4g32-n1536-k2048, i4g2048-n1536-k2048): one steady record: keeps c16u8 (the default's: c32u4) (no challenger beats the table's choice c16u8 (nearest c32u8: ×0.999 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.999))); c16u8: ×1.101 [1] i4g32-n1536-k2048, ×1.106 [2] i4g32-n1536-k2048, ×1.103 [85] i4g32-n1536-k2048, ×1.108 [1] i4g2048-n1536-k2048, ×1.109 [2] i4g2048-n1536-k2048, ×1.101 [85] i4g2048-n1536-k2048; break-even ×1.100 [1], ×1.104 [2], ×1.101 [85], ×1.108 [1], ×1.108 [2], ×1.097 [85]
 *   - i4 n6144 k1536 (cases i4g32-n6144-k1536, i4g512-n6144-k1536): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c32u4: ×0.909 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.908))); c32u8: ×1.100 [1] i4g32-n6144-k1536, ×1.100 [2] i4g32-n6144-k1536, ×1.101 [85] i4g32-n6144-k1536, ×1.082 [1] i4g512-n6144-k1536, ×1.079 [2] i4g512-n6144-k1536, ×1.081 [85] i4g512-n6144-k1536; break-even ×1.099 [1], ×1.098 [2], ×1.098 [85], ×1.080 [1], ×1.077 [2], ×1.081 [85]
 *   - i4 n1536 k6144 (cases i4g32-n1536-k6144, i4g2048-n1536-k6144): one steady record: keeps c16u8 (the default's: c32u4) (no challenger beats the table's choice c16u8 (nearest c32u8: ×1.003 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×1.002))); c16u8: ×1.103 [1] i4g32-n1536-k6144, ×1.105 [2] i4g32-n1536-k6144, ×1.098 [85] i4g32-n1536-k6144, ×1.106 [1] i4g2048-n1536-k6144, ×1.107 [2] i4g2048-n1536-k6144, ×1.107 [85] i4g2048-n1536-k6144; break-even ×1.102 [1], ×1.104 [2], ×1.092 [85], ×1.103 [1], ×1.106 [2], ×1.106 [85]
 *   - i4 n1536 k256 (case i4g32-n1536-k256): one steady record: keeps c32u4 (no candidate qualifies (nearest c16u8: ×1.062 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.075 (break-even ×1.052))); c16u8: ×1.062 [1], ×1.064 [2], ×1.066 [85]; break-even ×1.052 [1], ×1.052 [2], ×1.054 [85]
 *   - i4 n4096 k1536 (cases i4g32-n4096-k1536, i4g512-n4096-k1536): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c32u4: ×0.901 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.065 (break-even ×0.901))); c32u8: ×1.110 [1] i4g32-n4096-k1536, ×1.106 [2] i4g32-n4096-k1536, ×1.107 [85] i4g32-n4096-k1536, ×1.106 [1] i4g512-n4096-k1536, ×1.105 [2] i4g512-n4096-k1536, ×1.105 [85] i4g512-n4096-k1536; break-even ×1.109 [1], ×1.103 [2], ×1.102 [85], ×1.105 [1], ×1.104 [2], ×1.105 [85]
 *   - i4 n512 k1536 (cases i4g32-n512-k1536, i4g512-n512-k1536): one steady record: keeps c16u8 (the default's: c32u4) (no challenger beats the table's choice c16u8 (nearest c32u8: ×0.978 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.065 (break-even ×0.978))); c16u8: ×1.126 [1] i4g32-n512-k1536, ×1.125 [2] i4g32-n512-k1536, ×1.127 [85] i4g32-n512-k1536, ×1.112 [1] i4g512-n512-k1536, ×1.118 [2] i4g512-n512-k1536, ×1.121 [85] i4g512-n512-k1536; break-even ×1.126 [1], ×1.124 [2], ×1.123 [85], ×1.112 [1], ×1.118 [2], ×1.120 [85]
 *   - i4 n1536 k4096 (cases i4g32-n1536-k4096, i4g4096-n1536-k4096): one steady record: keeps c16u8 (the default's: c32u4) (no challenger beats the table's choice c16u8 (nearest c32u8: ×0.999 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.998))); c16u8: ×1.108 [1] i4g32-n1536-k4096, ×1.108 [2] i4g32-n1536-k4096, ×1.107 [85] i4g32-n1536-k4096, ×1.111 [1] i4g4096-n1536-k4096, ×1.110 [2] i4g4096-n1536-k4096, ×1.112 [85] i4g4096-n1536-k4096; break-even ×1.107 [1], ×1.107 [2], ×1.105 [85], ×1.110 [1], ×1.110 [2], ×1.111 [85]
 *   - i4 n12288 k1536 (case i4g32-n12288-k1536): one steady record: keeps c32u4 (no candidate qualifies (nearest c32u8: ×1.043 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.069 (break-even ×1.040))); c32u8: ×1.043 [1], ×1.043 [2], ×1.038 [85]; break-even ×1.040 [1], ×1.039 [2], ×1.035 [85]
 *   - i4 n1536 k12288 (case i4g32-n1536-k12288): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c16u8: ×0.997 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.065 (break-even ×0.997))); c32u8: ×1.112 [1], ×1.110 [2], ×1.112 [85]; break-even ×1.111 [1], ×1.110 [2], ×1.111 [85]
 *   - i8 n262144 k1536 (case i8-n262144-k1536): one steady record: keeps c32u4 (no candidate qualifies (nearest c32u2: ×0.999 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.065 (break-even ×0.999))); c32u2: ×0.999 [1], ×0.999 [2]; break-even ×0.999 [1], ×0.999 [2]
 *   - i4 n262144 k1536 (case i4g32-n262144-k1536): one steady record: keeps c32u4 (no candidate qualifies (nearest c32u16: ×1.044 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.069 (break-even ×1.039))); c32u16: ×1.044 [85]; break-even ×1.039 [85]
 *   - i4 n256 k3072 (case i4g32-n256-k3072): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c16u8: ×0.998 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.068 (break-even ×0.996))); c32u8: ×1.106 [85]; break-even ×1.105 [85]
 *   - i4 n1024 k256 (case i4g32-n1024-k256): one steady record: keeps c16u8 (the default's: c32u4) (no challenger beats the table's choice c16u8 (nearest c32u8: ×0.984 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.080 (break-even ×0.970))); c16u8: ×1.095 [85]; break-even ×1.085 [85]
 *   - i4 n256 k1024 (case i4g32-n256-k1024): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c16u8: ×0.994 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.066 (break-even ×0.993))); c32u8: ×1.101 [85]; break-even ×1.099 [85]
 *   - i4 n2048 k256 (case i4g32-n2048-k256): one steady record: keeps c32u4 (no candidate qualifies (nearest c16u8: ×1.066 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.069 (break-even ×1.062))); c16u8: ×1.066 [85]; break-even ×1.062 [85]
 *   - i4 n256 k2048 (case i4g32-n256-k2048): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c16u8: ×0.996 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.066 (break-even ×0.995))); c32u8: ×1.103 [85]; break-even ×1.100 [85]
 *   - i4 n262144 k256 (case i4g32-n262144-k256): one steady record: keeps c32u4 (no candidate qualifies (nearest c32u8: ×1.004 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.069 (break-even ×1.000))); c32u8: ×1.004 [85]; break-even ×1.000 [85]
 *   - i8 n256 k3072 (case i8-n256-k3072): one steady record: keeps c16u16 (the default's: c32u4) (no challenger beats the table's choice c16u16 (nearest c16u4: ×0.952 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.066 (break-even ×0.951))); c16u16: ×1.267 [85]; break-even ×1.264 [85]
 *   - i8 n256 k5120 (case i8-n256-k5120): one steady record: keeps c16u16 (the default's: c32u4) (no challenger beats the table's choice c16u16 (nearest c16u4: ×0.950 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.065 (break-even ×0.950))); c16u16: ×1.302 [85]; break-even ×1.301 [85]
 *   - i8 n1024 k256 (case i8-n1024-k256): one steady record: keeps c16u16 (the default's: c32u4) (no challenger beats the table's choice c16u16 (nearest c16u8: ×0.959 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.084 (break-even ×0.943))); c16u16: ×1.200 [85]; break-even ×1.195 [85]
 *   - i8 n256 k1024 (case i8-n256-k1024): one steady record: keeps c16u16 (the default's: c32u4) (no challenger beats the table's choice c16u16 (nearest c16u4: ×0.959 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.066 (break-even ×0.958))); c16u16: ×1.253 [85]; break-even ×1.251 [85]
 *   - i8 n2048 k256 (case i8-n2048-k256): one steady record: keeps c16u16 (the default's: c32u4) (no challenger beats the table's choice c16u16 (nearest c16u8: ×0.947 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.067 (break-even ×0.945))); c16u16: ×1.150 [85]; break-even ×1.147 [85]
 *   - i8 n256 k2048 (case i8-n256-k2048): one steady record: keeps c16u16 (the default's: c32u4) (no challenger beats the table's choice c16u16 (nearest c16u4: ×0.958 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.066 (break-even ×0.957))); c16u16: ×1.253 [85]; break-even ×1.251 [85]
 *   - i8 n262144 k256 (case i8-n262144-k256): one steady record: keeps c32u4 (no candidate qualifies (nearest c32u8: ×1.003 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.076 (break-even ×0.993))); c32u8: ×1.003 [85]; break-even ×0.993 [85]
 *   - i8 n256 k1536 (case i8-n256-k1536): one steady record: keeps c16u16 (the default's: c32u4) (no challenger beats the table's choice c16u16 (nearest c16u4: ×0.956 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.955))); c16u16: ×1.262 [1], ×1.260 [2], ×1.267 [85]; break-even ×1.261 [1], ×1.260 [2], ×1.264 [85]
 *   - i8 n1536 k256 (case i8-n1536-k256): one steady record: keeps c16u16 (the default's: c32u4) (no challenger beats the table's choice c16u16 (nearest c16u8: ×0.947 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.074 (break-even ×0.939))); c16u16: ×1.142 [1], ×1.149 [2], ×1.165 [85]; break-even ×1.132 [1], ×1.136 [2], ×1.136 [85]
 *   - i2 n12288 k1536 (case i2-n12288-k1536): one steady record: keeps c32u4 (no candidate qualifies (nearest c32u2: ×0.960 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.067 (break-even ×0.958))); c32u2: ×0.960 [1], ×0.961 [2], ×0.959 [85]; break-even ×0.958 [1], ×0.958 [2], ×0.958 [85]
 *   - i2 n1536 k12288 (case i2-n1536-k12288): one steady record: keeps c32u4 (no candidate qualifies (nearest c16u4: ×1.001 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.065 (break-even ×1.001))); c16u4: ×1.001 [1], ×1.000 [2], ×0.999 [85]; break-even ×1.001 [1], ×1.000 [2], ×0.995 [85]
 *   - i2 n262144 k1536 (case i2-n262144-k1536): one steady record: keeps c32u4 (no candidate qualifies (nearest c32u2: ×0.985 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.084 (break-even ×0.968))); c32u2: ×0.985 [85]; break-even ×0.968 [85]
 *   - i4 n10752 k2560 (case i4g32-n10752-k2560): one steady record: keeps c32u4 (no candidate qualifies (nearest c32u8: ×1.063 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×1.062))); c32u8: ×1.063 [1], ×1.064 [2], ×1.061 [85]; break-even ×1.062 [1], ×1.061 [2], ×1.056 [85]
 *   - i4 n2048 k2560 (cases i4g32-n2048-k2560, i4g512-n2048-k2560): one steady record: keeps c32u4 (the cases that share the key disagree, so the table's choice stays (i4g32-n2048-k2560 c32u8; i4g512-n2048-k2560 c16u8))
 *   - i4 n512 k2560 (cases i4g32-n512-k2560, i4g512-n512-k2560): one steady record: keeps c16u8 (the default's: c32u4) (no challenger beats the table's choice c16u8 (nearest c32u8: ×0.978 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.067 (break-even ×0.976))); c16u8: ×1.136 [1] i4g32-n512-k2560, ×1.136 [2] i4g32-n512-k2560, ×1.131 [85] i4g32-n512-k2560, ×1.126 [1] i4g512-n512-k2560, ×1.126 [2] i4g512-n512-k2560, ×1.117 [85] i4g512-n512-k2560; break-even ×1.135 [1], ×1.135 [2], ×1.129 [85], ×1.126 [1], ×1.125 [2], ×1.116 [85]
 *   - i4 n256 k2560 (case i4g32-n256-k2560): one steady record: keeps c16u8 (the default's: c32u4) (no challenger beats the table's choice c16u8 (nearest c32u8: ×0.999 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.998))); c32u8: ×1.109 [1], ×1.109 [2], ×1.105 [85]; break-even ×1.108 [1], ×1.108 [2], ×1.100 [85]
 *   - i4 n2560 k2048 (cases i4g32-n2560-k2048, i4g2048-n2560-k2048): one steady record: keeps c32u4 (the cases that share the key disagree, so the table's choice stays (i4g32-n2560-k2048 c16u8; i4g2048-n2560-k2048 c32u8))
 *   - i4 n10240 k2560 (cases i4g32-n10240-k2560, i4g512-n10240-k2560): one steady record: keeps c32u4 (no candidate qualifies (nearest c32u8: ×1.060 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.065 (break-even ×1.060))); c32u8: ×1.060 [1] i4g32-n10240-k2560, ×1.066 [2] i4g32-n10240-k2560, ×1.058 [85] i4g32-n10240-k2560, ×1.054 [1] i4g512-n10240-k2560, ×1.052 [2] i4g512-n10240-k2560, ×1.047 [85] i4g512-n10240-k2560; break-even ×1.060 [1], ×1.065 [2], ×1.052 [85], ×1.054 [1], ×1.052 [2], ×1.043 [85]
 *   - i4 n2560 k10240 (cases i4g32-n2560-k10240, i4g2048-n2560-k10240): one steady record: keeps c16u8 (the default's: c32u4) (no challenger beats the table's choice c16u8 (nearest c32u8: ×0.976 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.067 (break-even ×0.974))); c16u8: ×1.138 [1] i4g32-n2560-k10240, ×1.148 [2] i4g32-n2560-k10240, ×1.140 [85] i4g32-n2560-k10240, ×1.116 [1] i4g2048-n2560-k10240, ×1.113 [2] i4g2048-n2560-k10240, ×1.114 [85] i4g2048-n2560-k10240; break-even ×1.130 [1], ×1.147 [2], ×1.138 [85], ×1.113 [1], ×1.108 [2], ×1.110 [85]
 *   - i4 n2560 k256 (case i4g32-n2560-k256): one steady record: keeps c32u4 (no candidate qualifies (nearest c32u8: ×1.064 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.068 (break-even ×1.061))); c32u8: ×1.064 [1], ×1.082 [2], ×1.074 [85]; break-even ×1.061 [1], ×1.068 [2], ×1.067 [85]
 *   - i4 n4096 k2560 (cases i4g32-n4096-k2560, i4g512-n4096-k2560): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c32u4: ×0.900 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.068 (break-even ×0.898))); c32u8: ×1.111 [1] i4g32-n4096-k2560, ×1.117 [2] i4g32-n4096-k2560, ×1.108 [85] i4g32-n4096-k2560, ×1.112 [1] i4g512-n4096-k2560, ×1.110 [2] i4g512-n4096-k2560, ×1.103 [85] i4g512-n4096-k2560; break-even ×1.108 [1], ×1.111 [2], ×1.105 [85], ×1.110 [1], ×1.108 [2], ×1.098 [85]
 *   - i4 n1024 k2560 (cases i4g32-n1024-k2560, i4g512-n1024-k2560): one steady record: keeps c16u8 (the default's: c32u4) (no challenger beats the table's choice c16u8 (nearest c32u8: ×0.976 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.975))); c16u8: ×1.133 [1] i4g32-n1024-k2560, ×1.133 [2] i4g32-n1024-k2560, ×1.131 [85] i4g32-n1024-k2560, ×1.123 [1] i4g512-n1024-k2560, ×1.123 [2] i4g512-n1024-k2560, ×1.119 [85] i4g512-n1024-k2560; break-even ×1.132 [1], ×1.132 [2], ×1.125 [85], ×1.122 [1], ×1.123 [2], ×1.117 [85]
 *   - i4 n2560 k4096 (cases i4g32-n2560-k4096, i4g4096-n2560-k4096): one steady record: keeps c32u4 (the cases that share the key disagree, so the table's choice stays (i4g32-n2560-k4096 c16u8; i4g4096-n2560-k4096 c32u8))
 *   - i8 n262144 k2560 (case i8-n262144-k2560): one steady record: keeps c32u4 (no candidate qualifies (nearest c32u2: ×1.000 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.065 (break-even ×0.999))); c32u2: ×1.000 [1], ×0.999 [2]; break-even ×0.999 [1], ×0.999 [2]
 *   - i4 n262144 k2560 (case i4g32-n262144-k2560): one steady record: keeps c32u16 (the default's: c32u4) (no challenger beats the table's choice c32u16 (nearest c32u4: ×0.918 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.076 (break-even ×0.909))); c32u16: ×1.089 [85]; break-even ×1.078 [85]
 *   - i4 n256 k5120 (case i4g32-n256-k5120): one steady record: keeps c16u8 (the default's: c32u4) (no challenger beats the table's choice c16u8 (nearest c32u8: ×0.998 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.065 (break-even ×0.998))); c16u8: ×1.108 [85]; break-even ×1.106 [85]
 *   - i8 n256 k2560 (case i8-n256-k2560): one steady record: keeps c16u16 (the default's: c32u4) (no challenger beats the table's choice c16u16 (nearest c16u2: ×0.825 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.067 (break-even ×0.824))); c16u16: ×1.298 [1], ×1.296 [2], ×1.281 [85]; break-even ×1.297 [1], ×1.296 [2], ×1.277 [85]
 *   - i8 n2560 k256 (case i8-n2560-k256): one steady record: keeps c16u16 (the default's: c32u4) (no challenger beats the table's choice c16u16 (nearest c16u8: ×0.964 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.080 (break-even ×0.951))); c16u16: ×1.160 [1], ×1.160 [2], ×1.173 [85]; break-even ×1.148 [1], ×1.156 [2], ×1.170 [85]
 *   - i2 n262144 k2560 (case i2-n262144-k2560): one steady record: keeps c32u4 (no candidate qualifies (nearest c32u1: ×0.978 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.088 (break-even ×0.958))); c32u1: ×0.978 [85]; break-even ×0.958 [85]
 *   - i4 n15360 k3840 (case i4g32-n15360-k3840): one steady record: keeps c32u4 (no candidate qualifies (nearest c32u8: ×1.039 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.065 (break-even ×1.038))); c32u8: ×1.039 [1], ×1.040 [2], ×1.029 [85]; break-even ×1.038 [1], ×1.035 [2], ×1.026 [85]
 *   - i4 n8192 k3840 (case i4g32-n8192-k3840): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c32u4: ×0.898 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.067 (break-even ×0.896))); c32u8: ×1.113 [1], ×1.117 [2], ×1.109 [85]; break-even ×1.111 [1], ×1.116 [2], ×1.106 [85]
 *   - i4 n4096 k3840 (case i4g32-n4096-k3840): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c16u8: ×0.961 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.960))); c32u8: ×1.118 [1], ×1.115 [2], ×1.118 [85]; break-even ×1.113 [1], ×1.114 [2], ×1.118 [85]
 *   - i4 n2048 k3840 (case i4g32-n2048-k3840): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c16u8: ×0.998 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.997))); c32u8: ×1.113 [1], ×1.113 [2], ×1.111 [85]; break-even ×1.112 [1], ×1.112 [2], ×1.105 [85]
 *   - i4 n512 k3840 (case i4g32-n512-k3840): one steady record: keeps c16u8 (the default's: c32u4) (no challenger beats the table's choice c16u8 (nearest c32u8: ×0.976 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.975))); c16u8: ×1.133 [1], ×1.133 [2], ×1.137 [85]; break-even ×1.132 [1], ×1.133 [2], ×1.136 [85]
 *   - i4 n3840 k4096 (case i4g32-n3840-k4096): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c16u8: ×0.967 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.067 (break-even ×0.966))); c32u8: ×1.115 [1], ×1.116 [2], ×1.113 [85]; break-even ×1.114 [1], ×1.114 [2], ×1.111 [85]
 *   - i4 n3840 k8192 (case i4g32-n3840-k8192): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c16u8: ×0.968 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.065 (break-even ×0.968))); c32u8: ×1.115 [1], ×1.115 [2], ×1.117 [85]; break-even ×1.114 [1], ×1.113 [2], ×1.116 [85]
 *   - i4 n3840 k15360 (case i4g32-n3840-k15360): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c16u8: ×0.959 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.958))); c32u8: ×1.120 [1], ×1.118 [2], ×1.123 [85]; break-even ×1.119 [1], ×1.117 [2], ×1.119 [85]
 *   - i4 n262144 k3840 (case i4g32-n262144-k3840): one steady record: keeps c32u4 (no candidate qualifies (nearest c128u16: ×1.051 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.080 (break-even ×1.036))); c128u16: ×1.051 [1], ×1.055 [2]; break-even ×1.036 [1], ×1.053 [2]
 *   - i4 n1024 k7680 (case i4g32-n1024-k7680): one steady record: keeps c16u8 (the default's: c32u4) (no challenger beats the table's choice c16u8 (nearest c32u8: ×0.976 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.066 (break-even ×0.976))); c16u8: ×1.134 [85]; break-even ×1.129 [85]
 *   - i4 n4096 k1024 (case i4g32-n4096-k1024): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c32u4: ×0.910 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.066 (break-even ×0.909))); c32u8: ×1.099 [85]; break-even ×1.098 [85]
 *   - i4 n1024 k4096 (case i4g32-n1024-k4096): one steady record: keeps c16u8 (the default's: c32u4) (no challenger beats the table's choice c16u8 (nearest c32u8: ×0.975 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.067 (break-even ×0.973))); c16u8: ×1.133 [85]; break-even ×1.128 [85]
 *   - i4 n8192 k1024 (case i4g32-n8192-k1024): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c32u4: ×0.915 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.066 (break-even ×0.914))); c32u8: ×1.093 [85]; break-even ×1.091 [85]
 *   - i4 n1024 k8192 (case i4g32-n1024-k8192): one steady record: keeps c16u8 (the default's: c32u4) (no challenger beats the table's choice c16u8 (nearest c32u8: ×0.983 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.067 (break-even ×0.981))); c16u8: ×1.127 [85]; break-even ×1.125 [85]
 *   - i4 n3840 k1024 (case i4g32-n3840-k1024): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c32u4: ×0.911 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.067 (break-even ×0.909))); c32u8: ×1.098 [85]; break-even ×1.096 [85]
 *   - i4 n262144 k1024 (case i4g32-n262144-k1024): one steady record: keeps c32u4 (no candidate qualifies (nearest c32u16: ×1.024 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.083 (break-even ×1.006))); c32u16: ×1.024 [85]; break-even ×1.006 [85]
 *   - i4 n8192 k2816 (case i4g32-n8192-k2816): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c32u4: ×0.904 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.904))); c32u8: ×1.106 [1], ×1.104 [2], ×1.101 [85]; break-even ×1.105 [1], ×1.102 [2], ×1.095 [85]
 *   - i4 n4096 k2816 (case i4g32-n4096-k2816): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c16u8: ×0.971 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.970))); c32u8: ×1.114 [1], ×1.110 [2], ×1.115 [85]; break-even ×1.114 [1], ×1.107 [2], ×1.111 [85]
 *   - i4 n2048 k2816 (case i4g32-n2048-k2816): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c16u8: ×0.999 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.065 (break-even ×0.999))); c32u8: ×1.108 [1], ×1.110 [2], ×1.109 [85]; break-even ×1.107 [1], ×1.108 [2], ×1.108 [85]
 *   - i4 n2112 k2816 (case i4g32-n2112-k2816): one steady record: keeps c16u8 (the default's: c32u4) (no challenger beats the table's choice c16u8 (nearest c32u8: ×1.000 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.065 (break-even ×1.000))); c16u8: ×1.109 [1], ×1.107 [2], ×1.106 [85]; break-even ×1.106 [1], ×1.102 [2], ×1.102 [85]
 *   - i4 n1024 k2816 (case i4g32-n1024-k2816): one steady record: keeps c16u8 (the default's: c32u4) (no challenger beats the table's choice c16u8 (nearest c32u8: ×0.978 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.065 (break-even ×0.978))); c16u8: ×1.130 [1], ×1.127 [2], ×1.122 [85]; break-even ×1.129 [1], ×1.126 [2], ×1.115 [85]
 *   - i4 n128 k2816 (case i4g32-n128-k2816): one steady record: keeps c16u8 (the default's: c32u4) (no challenger beats the table's choice c16u8 (nearest c32u8: ×0.976 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.065 (break-even ×0.976))); c16u8: ×1.135 [1], ×1.132 [2], ×1.135 [85]; break-even ×1.135 [1], ×1.132 [2], ×1.134 [85]
 *   - i4 n2816 k4096 (case i4g32-n2816-k4096): one steady record: keeps c16u8 (the default's: c32u4) (no challenger beats the table's choice c16u8 (nearest c32u8: ×0.974 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.973))); c16u8: ×1.139 [1], ×1.137 [2], ×1.142 [85]; break-even ×1.133 [1], ×1.135 [2], ×1.139 [85]
 *   - i4 n2816 k8192 (case i4g32-n2816-k8192): one steady record: keeps c16u8 (the default's: c32u4) (no challenger beats the table's choice c16u8 (nearest c32u8: ×0.975 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.065 (break-even ×0.974))); c16u8: ×1.141 [1], ×1.144 [2], ×1.144 [85]; break-even ×1.140 [1], ×1.140 [2], ×1.143 [85]
 *   - i4 n2816 k2112 (case i4g32-n2816-k2112): one steady record: keeps c32u8 (the default's: c32u4) (no challenger beats the table's choice c32u8 (nearest c16u8: ×0.994 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.993))); c32u8: ×1.148 [1], ×1.147 [2], ×1.146 [85]; break-even ×1.147 [1], ×1.145 [2], ×1.145 [85]
 *   - i4 n262144 k2816 (case i4g32-n262144-k2816): one steady record: keeps c32u16 (the default's: c32u4) (no challenger beats the table's choice c32u16 (nearest c64u16: ×0.997 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.067 (break-even ×0.995))); c64u16: ×1.127 [1], ×1.127 [2]; break-even ×1.121 [1], ×1.122 [2]
 *   - bf16 n8960 k1536 (case bf16-n8960-k1536): one steady record: keeps c16u8 (no candidate qualifies (nearest c32u16: ×1.039 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.065 (break-even ×1.039))); c32u16: ×1.039 [35], ×1.045 [71], ×1.041 [83], ×1.046 [84], ×1.039 [85]; break-even ×1.039 [35], ×1.043 [71], ×1.039 [83], ×1.046 [84], ×1.038 [85]
 *   - bf16 n2048 k1536 (case bf16-n2048-k1536): one steady record: keeps c16u16 (no candidate qualifies (nearest c16u8: ×1.059 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.067 (break-even ×1.057))); c16u8: ×1.059 [35], ×1.057 [71], ×1.052 [83], ×1.050 [84], ×1.115 [85]; break-even ×1.057 [35], ×1.057 [71], ×1.049 [83], ×1.047 [84], ×1.110 [85]
 *   - bf16 n256 k1536 (case bf16-n256-k1536): one steady record: keeps c16u16 (no candidate qualifies (nearest c16u8: ×1.027 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.065 (break-even ×1.027))); c16u8: ×1.027 [35], ×1.027 [71], ×1.028 [83], ×1.029 [84], ×1.114 [85]; break-even ×1.027 [35], ×1.027 [71], ×1.028 [83], ×1.028 [84], ×1.112 [85]
 *   - bf16 n1536 k2048 (case bf16-n1536-k2048): one steady record: keeps c16u8 (no candidate qualifies (nearest c16u16: ×0.956 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.066 (break-even ×0.955))); c16u16: ×0.956 [35], ×0.950 [71], ×0.964 [83], ×0.952 [84]; break-even ×0.955 [35], ×0.949 [71], ×0.958 [83], ×0.950 [84]
 *   - bf16 n6144 k1536 (case bf16-n6144-k1536): one steady record: keeps c16u8 (no candidate qualifies (nearest c16u16: ×1.015 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.066 (break-even ×1.014))); c16u16: ×1.015 [35], ×1.014 [71], ×1.015 [83], ×1.022 [84]; break-even ×1.014 [35], ×1.013 [71], ×1.014 [83], ×1.019 [84]
 *   - bf16 n1536 k6144 (case bf16-n1536-k6144): one steady record: keeps c16u16 (no candidate qualifies (nearest c16u8: ×1.047 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.065 (break-even ×1.046))); c16u8: ×1.047 [35], ×1.057 [71], ×1.045 [83], ×1.044 [84], ×1.119 [85]; break-even ×1.046 [35], ×1.057 [71], ×1.043 [83], ×1.042 [84], ×1.119 [85]
 *   - bf16 n1536 k256 (case bf16-n1536-k256): one steady record: keeps c16u8 (the default's: c32u16) (no challenger beats the table's choice c16u8 (nearest c16u16: ×0.975 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.076 (break-even ×0.965))); c16u8: ×1.212 [35], ×1.205 [71], ×1.216 [83], ×1.202 [84], ×1.303 [85]; break-even ×1.201 [35], ×1.203 [71], ×1.204 [83], ×1.187 [84], ×1.296 [85]
 *   - bf16 n4096 k1536 (case bf16-n4096-k1536): one steady record: keeps c16u16 (the default's: c16u8) (no challenger beats the table's choice c16u16 (nearest c16u8: ×0.936 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.067 (break-even ×0.934))); c16u16: ×1.069 [35], ×1.070 [71], ×1.074 [83], ×1.069 [84]; break-even ×1.067 [35], ×1.069 [71], ×1.072 [83], ×1.068 [84]
 *   - bf16 n512 k1536 (case bf16-n512-k1536): one steady record: keeps c16u16 (no candidate qualifies (nearest c16u8: ×1.028 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.067 (break-even ×1.026))); c16u8: ×1.028 [35], ×1.032 [71], ×1.027 [83], ×1.027 [84], ×1.121 [85]; break-even ×1.026 [35], ×1.031 [71], ×1.022 [83], ×1.024 [84], ×1.119 [85]
 *   - bf16 n1536 k4096 (case bf16-n1536-k4096): one steady record: keeps c16u16 (no candidate qualifies (nearest c16u8: ×1.047 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.066 (break-even ×1.047))); c16u8: ×1.047 [35], ×1.051 [71], ×1.048 [83], ×1.046 [84], ×1.113 [85]; break-even ×1.047 [35], ×1.051 [71], ×1.048 [83], ×1.043 [84], ×1.109 [85]
 *   - bf16 n12288 k1536 (case bf16-n12288-k1536): one steady record: keeps c16u8 (no candidate qualifies (nearest c16u16: ×1.011 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.065 (break-even ×1.011))); c16u16: ×1.011 [35], ×1.012 [71], ×1.016 [83], ×1.013 [84]; break-even ×1.011 [35], ×1.012 [71], ×1.011 [83], ×1.008 [84]
 *   - bf16 n1536 k12288 (case bf16-n1536-k12288): one steady record: keeps c16u16 (no candidate qualifies (nearest c16u8: ×1.040 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.066 (break-even ×1.039))); c16u8: ×1.040 [35], ×1.051 [71], ×1.043 [83], ×1.045 [84], ×1.114 [85]; break-even ×1.039 [35], ×1.050 [71], ×1.039 [83], ×1.043 [84], ×1.110 [85]
 *   - bf16 n262144 k1536 (case bf16-n262144-k1536): one steady record: keeps c32u4 (no candidate qualifies (nearest c16u8: ×1.027 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-19T12-43-27.json, under its bar ×1.069 (break-even ×1.023))); c16u8: ×1.027 [83], ×1.029 [84], ×1.026 [85]; break-even ×1.023 [83], ×1.026 [84], ×1.026 [85]
 *   - bf16 n10752 k2560 (case bf16-n10752-k2560): one steady record: keeps c16u8 (no candidate qualifies (nearest c32u8: ×1.028 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.067 (break-even ×1.026))); c32u8: ×1.028 [35], ×1.029 [71], ×1.070 [83], ×1.066 [84], ×1.035 [85]; break-even ×1.026 [35], ×1.028 [71], ×1.063 [83], ×1.065 [84], ×1.033 [85]
 *   - bf16 n2048 k2560 (case bf16-n2048-k2560): one steady record: keeps c16u8 (no candidate qualifies (nearest c16u16: ×0.977 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.066 (break-even ×0.976))); c16u16: ×0.977 [35], ×0.973 [71], ×0.973 [83], ×0.968 [84]; break-even ×0.976 [35], ×0.972 [71], ×0.971 [83], ×0.964 [84]
 *   - bf16 n512 k2560 (case bf16-n512-k2560): one steady record: keeps c16u16 (no candidate qualifies (nearest c16u8: ×1.030 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.066 (break-even ×1.029))); c16u8: ×1.030 [35], ×1.028 [71], ×1.031 [83], ×1.029 [84], ×1.124 [85]; break-even ×1.029 [35], ×1.028 [71], ×1.025 [83], ×1.027 [84], ×1.124 [85]
 *   - bf16 n256 k2560 (case bf16-n256-k2560): one steady record: keeps c16u16 (no candidate qualifies (nearest c16u8: ×1.030 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.065 (break-even ×1.029))); c16u8: ×1.030 [35], ×1.032 [71], ×1.031 [83], ×1.033 [84], ×1.118 [85]; break-even ×1.029 [35], ×1.031 [71], ×1.027 [83], ×1.032 [84], ×1.115 [85]
 *   - bf16 n2560 k2048 (case bf16-n2560-k2048): one steady record: keeps c16u8 (no candidate qualifies (nearest c16u16: ×0.945 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.065 (break-even ×0.944))); c16u16: ×0.945 [35], ×0.944 [71], ×0.942 [83], ×0.949 [84]; break-even ×0.944 [35], ×0.942 [71], ×0.939 [83], ×0.948 [84]
 *   - bf16 n10240 k2560 (case bf16-n10240-k2560): one steady record: keeps c32u4 (no candidate qualifies (nearest c32u8: ×1.009 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.066 (break-even ×1.008))); c32u8: ×1.009 [35], ×1.013 [71], ×1.036 [83], ×1.048 [84], ×1.017 [85]; break-even ×1.008 [35], ×1.009 [71], ×1.035 [83], ×1.046 [84], ×1.013 [85]
 *   - bf16 n2560 k10240 (case bf16-n2560-k10240): one steady record: keeps c16u8 (no candidate qualifies (nearest c16u16: ×1.028 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.065 (break-even ×1.027))); c16u16: ×1.028 [35], ×1.022 [71], ×1.016 [83], ×1.017 [84]; break-even ×1.027 [35], ×1.022 [71], ×1.008 [83], ×1.015 [84]
 *   - bf16 n2560 k256 (case bf16-n2560-k256): one steady record: keeps c16u16 (no candidate qualifies (nearest c16u8: ×1.019 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.068 (break-even ×1.016))); c16u8: ×1.019 [35], ×1.009 [71], ×0.996 [83], ×1.005 [84], ×1.039 [85]; break-even ×1.016 [35], ×1.008 [71], ×0.989 [83], ×0.997 [84], ×1.039 [85]
 *   - bf16 n4096 k2560 (case bf16-n4096-k2560): one steady record: keeps c16u16 (the default's: c16u8) (no challenger beats the table's choice c16u16 (nearest c16u8: ×0.893 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.070 (break-even ×0.889))); c16u16: ×1.119 [35], ×1.121 [71], ×1.127 [83], ×1.123 [84]; break-even ×1.114 [35], ×1.118 [71], ×1.123 [83], ×1.123 [84]
 *   - bf16 n1024 k2560 (case bf16-n1024-k2560): one steady record: keeps c16u16 (no candidate qualifies (nearest c16u8: ×1.028 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.065 (break-even ×1.028))); c16u8: ×1.028 [35], ×1.026 [71], ×1.030 [83], ×1.026 [84], ×1.122 [85]; break-even ×1.028 [35], ×1.026 [71], ×1.024 [83], ×1.023 [84], ×1.122 [85]
 *   - bf16 n2560 k4096 (case bf16-n2560-k4096): one steady record: keeps c16u8 (no candidate qualifies (nearest c16u4: ×1.024 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.071 (break-even ×1.018))); c16u4: ×1.024 [35], ×1.023 [71], ×1.036 [83], ×1.012 [84]; break-even ×1.018 [35], ×1.022 [71], ×1.009 [83], ×0.997 [84]
 *   - bf16 n262144 k2560 (case bf16-n262144-k2560): one steady record: keeps c32u4 (no candidate qualifies (nearest c16u1: ×1.025 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-19T12-43-27.json, under its bar ×1.066 (break-even ×1.024))); c16u1: ×1.025 [83], ×1.023 [84]; break-even ×1.024 [83], ×1.016 [84]
 * - reorder class (parallelShapes, M = 1 to 8): 2 adopted, 114 kept
 *   - i4 g32 n8960 k1536 (case i4g32-n8960-k1536): one steady record: keeps parallel-l4 with row blocks of 8 (the default's: parallel-l4 with row blocks of 4) (no candidate qualifies (nearest staged-l8: staged-l8 has no time at M=4 in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, which timed it at M=1 (a parallel row serves M = 1 to 8))); staged-l8: ×1.676 [1], ×1.664 [2], ×1.657 [85]; break-even ×1.674 [1], ×1.654 [2], ×1.634 [85]
 *   - i4 g32 n2048 k1536 (case i4g32-n2048-k1536): one steady record: keeps parallel-l4 with row blocks of 2 (no candidate qualifies (nearest staged-l16: staged-l16r2 has no time at M=4 in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, which timed it at M=1 (a parallel row serves M = 1 to 8))); staged-l16: ×2.186 [1], ×2.184 [2], ×2.175 [85]; break-even ×2.181 [1], ×2.181 [2], ×2.171 [85]
 *   - i4 g32 n256 k1536 (case i4g32-n256-k1536): one steady record: keeps staged-l16 (the default's: parallel-l32 with row blocks of 2) (no challenger beats the table's choice staged-l16 (nearest parallel-l32: ×0.687 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.071 (break-even ×0.684))); staged-l32: ×1.568 [1], ×1.566 [2], ×1.553 [85]; break-even ×1.567 [1], ×1.565 [2], ×1.552 [85]
 *   - i4 g32 n1536 k2048 (case i4g32-n1536-k2048): one steady record: keeps staged-l32 (no candidate qualifies (nearest staged-l16: ×0.955 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.067 (break-even ×0.953))); staged-l16: ×0.955 [1], ×0.962 [2], ×0.962 [85]; break-even ×0.953 [1], ×0.960 [2], ×0.960 [85]
 *   - i4 g32 n6144 k1536 (case i4g32-n6144-k1536): one steady record: keeps parallel-l4 with row blocks of 4 (no candidate qualifies (nearest staged-l16: staged-l16 has no time at M=4 in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, which timed it at M=1 (a parallel row serves M = 1 to 8))); staged-l16: ×1.765 [1], ×1.782 [2], ×1.785 [85]; break-even ×1.764 [1], ×1.780 [2], ×1.784 [85]
 *   - i4 g32 n1536 k6144 (case i4g32-n1536-k6144): one steady record: keeps staged-l32 (the default's: staged-l32 with row blocks of 2) (no candidate qualifies (nearest staged-l16: ×0.906 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.067 (break-even ×0.904))); staged-l16: ×0.906 [1], ×0.896 [2]; break-even ×0.904 [1], ×0.896 [2]
 *   - i4 g32 n1536 k256 (case i4g32-n1536-k256): one steady record: keeps staged-l8 with row blocks of 2 (the default's: parallel-l4) (no challenger beats the table's choice staged-l8 (nearest parallel-l4: ×0.843 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.071 (break-even ×0.838))); staged-l8: ×1.187 [1], ×1.164 [2], ×1.169 [85]; break-even ×1.180 [1], ×1.161 [2], ×1.160 [85]
 *   - i4 g32 n4096 k1536 (case i4g32-n4096-k1536): one steady record: keeps parallel-l4 with row blocks of 4 (no candidate qualifies (nearest staged-l16: staged-l16 is slower than the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json at M=4 (×0.887))); staged-l16: ×1.792 [1], ×1.795 [2], ×1.801 [85]; break-even ×1.789 [1], ×1.792 [2], ×1.795 [85]
 *   - i4 g32 n512 k1536 (case i4g32-n512-k1536): one steady record: keeps staged-l32 (the default's: parallel-l32) (no challenger beats the table's choice staged-l32 (nearest staged-l16: ×0.979 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.067 (break-even ×0.977))); staged-l32: ×2.264 [1], ×2.257 [2], ×2.238 [85]; break-even ×2.260 [1], ×2.252 [2], ×2.216 [85]
 *   - i4 g32 n1536 k4096 (case i4g32-n1536-k4096): one steady record: keeps staged-l32 (no candidate qualifies (nearest staged-l16: ×0.935 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.067 (break-even ×0.933))); staged-l16: ×0.935 [1], ×0.936 [2], ×0.928 [85]; break-even ×0.933 [1], ×0.935 [2], ×0.925 [85]
 *   - i4 g32 n12288 k1536 (case i4g32-n12288-k1536): one steady record: keeps parallel-l4 with row blocks of 4 (no candidate qualifies (nearest staged-l8: staged-l8r4 has no time at M=4 in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, which timed it at M=1 (a parallel row serves M = 1 to 8))); staged-l8: ×1.906 [1], ×1.898 [2], ×1.909 [85]; break-even ×1.905 [1], ×1.895 [2], ×1.905 [85]
 *   - i4 g32 n1536 k12288 (case i4g32-n1536-k12288): one steady record: keeps staged-l32 (the default's: staged-l32 with row blocks of 2) (no candidate qualifies (nearest staged-l16: ×0.888 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.887))); staged-l16: ×0.888 [1], ×0.884 [2]; break-even ×0.887 [1], ×0.884 [2]
 *   - i8 n262144 k1536 (case i8-n262144-k1536): one steady record: keeps staged-l16 with row blocks of 8 (the default's: parallel-l16) (no challenger beats the table's choice staged-l16 (nearest parallel-l16: ×0.801 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.065 (break-even ×0.801))); staged-l16: ×1.249 [1], ×1.249 [2], ×1.247 [85]; break-even ×1.248 [1], ×1.249 [2], ×1.243 [85]
 *     - subgroup32-l8 meets the rule too (qualifies by ×1.249 at M=1): a Session option, not a row
 *   - i4 g32 n262144 k1536 (case i4g32-n262144-k1536): one steady record: keeps staged-l8 with row blocks of 4 (the default's: no row (c32u4)) (no challenger beats the table's choice staged-l8 (nearest c32u4: ×0.637 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.069 (break-even ×0.635))); staged-l8: ×1.569 [85]; break-even ×1.563 [85]
 *   - i4 g32 n256 k3072 (case i4g32-n256-k3072): one steady record: keeps staged-l32 (the default's: parallel-l32) (no challenger beats the table's choice staged-l32 (nearest parallel-l32: ×0.525 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.066 (break-even ×0.525))); staged-l32: ×1.904 [85]; break-even ×1.902 [85]
 *   - i4 g32 n1024 k256 (case i4g32-n1024-k256): one steady record: keeps staged-l8 with row blocks of 2 (the default's: no row (c32u4)) (no challenger beats the table's choice staged-l8 (nearest staged-l16: ×1.000 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.065 (break-even ×1.000))); staged-l8: ×1.738 [85]; break-even ×1.738 [85]
 *   - i4 g32 n256 k1024 (case i4g32-n256-k1024): one steady record: keeps staged-l32 (the default's: parallel-l32) (no challenger beats the table's choice staged-l32 (nearest staged-l16: ×0.948 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.065 (break-even ×0.948))); staged-l32: ×1.478 [85]; break-even ×1.474 [85]
 *   - i4 g32 n2048 k256 (case i4g32-n2048-k256): one steady record: keeps staged-l8 with row blocks of 2 (the default's: no row (c32u4)) (no challenger beats the table's choice staged-l8 (nearest c32u4: ×0.586 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.066 (break-even ×0.585))); staged-l8: ×1.707 [85]; break-even ×1.705 [85]
 *   - i4 g32 n256 k2048 (case i4g32-n256-k2048): one steady record: keeps staged-l32 (the default's: no row (c32u4)) (no challenger beats the table's choice staged-l32 (nearest c32u4: ×0.147 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.069 (break-even ×0.147))); staged-l32: ×6.780 [85]; break-even ×6.758 [85]
 *   - i4 g32 n262144 k256 (case i4g32-n262144-k256): one steady record: keeps staged-l4 with row blocks of 8 (the default's: no row (c32u4)) (no challenger beats the table's choice staged-l4 (nearest staged-l2: ×0.922 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.066 (break-even ×0.920))); staged-l4: ×1.968 [85]; break-even ×1.960 [85]
 *   - i8 n256 k3072 (case i8-n256-k3072): one steady record: keeps staged-l32 (the default's: no row (c32u4)) (no challenger beats the table's choice staged-l32 (nearest parallel-l32: ×0.895 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.067 (break-even ×0.893))); staged-l32: ×8.111 [85]; break-even ×8.088 [85]
 *   - i8 n256 k5120 (case i8-n256-k5120): one steady record: keeps staged-l32 (the default's: no row (c32u4)) (no challenger beats the table's choice staged-l32 (nearest c32u4: ×0.107 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.066 (break-even ×0.107))); staged-l32: ×9.356 [85]; break-even ×9.346 [85]
 *   - i8 n1024 k256 (case i8-n1024-k256): one steady record: keeps staged-l16 with row blocks of 2 (the default's: no row (c32u4)) (no challenger beats the table's choice staged-l16 (nearest parallel-l8: ×1.000 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.065 (break-even ×1.000))); parallel-l8: ×1.966 [85]; break-even ×1.963 [85]
 *   - i8 n256 k1024 (case i8-n256-k1024): one steady record: keeps staged-l32 (the default's: no row (c32u4)) (no challenger beats the table's choice staged-l32 (nearest c32u4: ×0.189 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.071 (break-even ×0.188))); staged-l32: ×5.288 [85]; break-even ×5.261 [85]
 *   - i8 n2048 k256 (case i8-n2048-k256): one steady record: keeps staged-l16 with row blocks of 2 (the default's: no row (c32u4)) (no challenger beats the table's choice staged-l16 (nearest parallel-l8: ×0.956 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.095 (break-even ×0.930))); staged-l16: ×1.860 [85]; break-even ×1.808 [85]
 *   - i8 n256 k2048 (case i8-n256-k2048): one steady record: keeps staged-l32 (the default's: no row (c32u4)) (no challenger beats the table's choice staged-l32 (nearest c32u4: ×0.141 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.067 (break-even ×0.141))); staged-l32: ×7.081 [85]; break-even ×7.066 [85]
 *   - i8 n262144 k256 (case i8-n262144-k256): one steady record: parallel-l4 with row blocks of 4 (the default's: no row (c32u4)) -> parallel-l4 with row blocks of 8 (×1.276 [85]; break-even ×1.269 [85]); at the other row counts: ×1.569 [85] M=4, ×1.375 [85] M=8
 *   - i4 g512 n2048 k1536 (case i4g512-n2048-k1536): one steady record: keeps staged-l16 with row blocks of 2 (the default's: parallel-l4) (no challenger beats the table's choice staged-l16 (nearest staged-l32: ×0.811 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.067 (break-even ×0.809))); staged-l32: ×1.740 [1], ×1.739 [2]; break-even ×1.737 [1], ×1.736 [2]
 *   - i4 g512 n256 k1536 (case i4g512-n256-k1536): one steady record: keeps staged-l32 (the default's: parallel-l32) (no challenger beats the table's choice staged-l32 (nearest staged-l16: ×0.929 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.065 (break-even ×0.929))); staged-l32: ×1.578 [1], ×1.582 [2], ×1.576 [85]; break-even ×1.575 [1], ×1.580 [2], ×1.572 [85]
 *   - i4 g2048 n1536 k2048 (case i4g2048-n1536-k2048): one steady record: keeps packed-l32 (the default takes packed activations, whose kernels the sweep does not measure)
 *   - i4 g512 n6144 k1536 (case i4g512-n6144-k1536): one steady record: keeps staged-l16 with row blocks of 2 (the default's: parallel-l4) (no challenger beats the table's choice staged-l16 (nearest parallel-l4: ×0.578 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.067 (break-even ×0.577))); staged-l16: ×1.730 [1], ×1.730 [2], ×1.711 [85]; break-even ×1.727 [1], ×1.729 [2], ×1.711 [85]
 *   - i4 g2048 n1536 k6144 (case i4g2048-n1536-k6144): one steady record: keeps packed-l32 (the default takes packed activations, whose kernels the sweep does not measure)
 *   - i8 n256 k1536 (case i8-n256-k1536): one steady record: keeps staged-l32 (the default's: parallel-l32) (no challenger beats the table's choice staged-l32 (nearest parallel-l32: ×0.882 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.068 (break-even ×0.880))); staged-l32: ×1.133 [1], ×1.133 [2], ×1.129 [85]; break-even ×1.130 [1], ×1.130 [2], ×1.124 [85]
 *   - i8 n1536 k256 (case i8-n1536-k256): one steady record: keeps parallel-l4 (no candidate qualifies (nearest staged-l16: staged-l16r2 has no time at M=4 in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, which timed it at M=1 (a parallel row serves M = 1 to 8))); staged-l16: ×1.188 [1], ×1.184 [2], ×1.152 [85]; break-even ×1.187 [1], ×1.183 [2], ×1.147 [85]
 *   - i4 g512 n4096 k1536 (case i4g512-n4096-k1536): one steady record: keeps staged-l16 with row blocks of 2 (the default's: parallel-l4) (no challenger beats the table's choice staged-l16 (nearest parallel-l4: ×0.566 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.070 (break-even ×0.563))); staged-l16: ×1.767 [1], ×1.765 [2], ×1.760 [85]; break-even ×1.759 [1], ×1.757 [2], ×1.756 [85]
 *   - i4 g512 n512 k1536 (case i4g512-n512-k1536): one steady record: keeps staged-l32 (the default's: parallel-l32) (no challenger beats the table's choice staged-l32 (nearest staged-l16: ×0.983 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.067 (break-even ×0.981))); staged-l32: ×2.262 [1], ×2.279 [2], ×2.253 [85]; break-even ×2.257 [1], ×2.278 [2], ×2.243 [85]
 *   - i4 g4096 n1536 k4096 (case i4g4096-n1536-k4096): one steady record: keeps packed-l32 (the default takes packed activations, whose kernels the sweep does not measure)
 *   - i2 n12288 k1536 (case i2-n12288-k1536): one steady record: keeps staged-l4 with row blocks of 4 (the default's: parallel-l2) (no challenger beats the table's choice staged-l4 (nearest parallel-l2: ×0.708 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.708))); staged-l4: ×1.412 [1], ×1.417 [2], ×1.417 [85]; break-even ×1.411 [1], ×1.414 [2], ×1.415 [85]
 *   - i2 n1536 k12288 (case i2-n1536-k12288): one steady record: keeps packed-l32 (the default takes packed activations, whose kernels the sweep does not measure)
 *   - i2 n262144 k1536 (case i2-n262144-k1536): one steady record: keeps staged-l2 with row blocks of 8 (the default's: no row (c32u4)) (no challenger beats the table's choice staged-l2 (nearest staged-l4: ×0.950 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.076 (break-even ×0.940))); staged-l2: ×1.546 [85]; break-even ×1.516 [85]
 *   - i4 g32 n10752 k2560 (case i4g32-n10752-k2560): one steady record: keeps parallel-l4 with row blocks of 8 (the default's: parallel-l4 with row blocks of 4) (no candidate qualifies (nearest staged-l8: staged-l8r4 is slower than the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json at M=4 (×0.996))); staged-l8: ×1.837 [1], ×1.850 [2], ×1.864 [85]; break-even ×1.831 [1], ×1.849 [2], ×1.861 [85]
 *   - i4 g32 n2048 k2560 (case i4g32-n2048-k2560): one steady record: keeps staged-l16 with row blocks of 2 (the default's: parallel-l4 with row blocks of 2) (no challenger beats the table's choice staged-l16 (nearest parallel-l4: ×0.407 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.407))); staged-l16: ×2.457 [1], ×2.465 [2], ×2.460 [85]; break-even ×2.454 [1], ×2.464 [2], ×2.456 [85]
 *   - i4 g32 n512 k2560 (case i4g32-n512-k2560): one steady record: keeps staged-l32 (the default's: parallel-l32) (no challenger beats the table's choice staged-l32 (nearest staged-l16: ×0.914 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.068 (break-even ×0.911))); staged-l32: ×2.652 [1], ×2.647 [2], ×2.633 [85]; break-even ×2.648 [1], ×2.643 [2], ×2.626 [85]
 *   - i4 g32 n256 k2560 (case i4g32-n256-k2560): one steady record: keeps staged-l32 (the default's: parallel-l32) (no challenger beats the table's choice staged-l32 (nearest staged-l16: ×0.850 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.067 (break-even ×0.848))); staged-l32: ×1.757 [1], ×1.758 [2], ×1.755 [85]; break-even ×1.754 [1], ×1.752 [2], ×1.747 [85]
 *   - i4 g32 n2560 k2048 (case i4g32-n2560-k2048): one steady record: keeps staged-l32 (no candidate qualifies (nearest staged-l16: ×1.068 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.069 (break-even ×1.064))); staged-l16: ×1.068 [1], ×1.069 [2], ×1.073 [85]; break-even ×1.064 [1], ×1.068 [2], ×1.072 [85]
 *   - i4 g32 n10240 k2560 (case i4g32-n10240-k2560): one steady record: keeps parallel-l4 with row blocks of 8 (the default's: parallel-l4 with row blocks of 4) (no candidate qualifies (nearest staged-l16: staged-l16 has no time at M=4 in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, which timed it at M=1 (a parallel row serves M = 1 to 8))); staged-l16: ×1.859 [1], ×1.854 [2], ×1.870 [85]; break-even ×1.852 [1], ×1.853 [2], ×1.861 [85]
 *   - i4 g32 n2560 k10240 (case i4g32-n2560-k10240): one steady record: keeps staged-l32 with row blocks of 2 (no candidate qualifies (nearest staged-l16: ×1.021 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.069 (break-even ×1.017))); staged-l16: ×1.021 [1], ×1.025 [2], ×1.022 [85]; break-even ×1.017 [1], ×1.023 [2], ×1.015 [85]
 *   - i4 g32 n2560 k256 (case i4g32-n2560-k256): one steady record: keeps parallel-l4 with row blocks of 2 (no candidate qualifies (nearest staged-l8: staged-l8r2 has no time at M=4 in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, which timed it at M=1 (a parallel row serves M = 1 to 8))); staged-l8: ×1.274 [1], ×1.285 [2], ×1.256 [85]; break-even ×1.270 [1], ×1.284 [2], ×1.254 [85]
 *   - i4 g32 n4096 k2560 (case i4g32-n4096-k2560): one steady record: keeps parallel-l4 with row blocks of 2 (no candidate qualifies (nearest staged-l16: staged-l16r2 has no time at M=4 in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, which timed it at M=1 (a parallel row serves M = 1 to 8))); staged-l16: ×1.875 [1], ×1.886 [2], ×1.887 [85]; break-even ×1.874 [1], ×1.883 [2], ×1.884 [85]
 *   - i4 g32 n1024 k2560 (case i4g32-n1024-k2560): one steady record: keeps staged-l16 with row blocks of 2 (the default's: parallel-l32 with row blocks of 2) (no challenger beats the table's choice staged-l16 (nearest parallel-l32: ×0.245 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.065 (break-even ×0.245))); staged-l32: ×4.459 [1], ×4.445 [2], ×4.409 [85]; break-even ×4.450 [1], ×4.442 [2], ×4.395 [85]
 *   - i4 g32 n2560 k4096 (case i4g32-n2560-k4096): one steady record: keeps staged-l32 with row blocks of 2 (no candidate qualifies (nearest staged-l16: ×1.064 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.070 (break-even ×1.059))); staged-l16: ×1.064 [1], ×1.070 [2], ×1.066 [85]; break-even ×1.059 [1], ×1.069 [2], ×1.060 [85]
 *   - i8 n262144 k2560 (case i8-n262144-k2560): one steady record: keeps staged-l16 with row blocks of 8 (the default's: parallel-l16) (no challenger beats the table's choice staged-l16 (nearest parallel-l16: ×0.813 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.065 (break-even ×0.813))); staged-l8: ×1.230 [1], ×1.229 [2], ×1.231 [85]; break-even ×1.230 [1], ×1.229 [2], ×1.229 [85]
 *     - subgroup32-l8 meets the rule too (qualifies by ×1.230 at M=1): a Session option, not a row
 *   - i4 g32 n262144 k2560 (case i4g32-n262144-k2560): one steady record: keeps staged-l8 with row blocks of 4 (the default's: no row (c32u4)) (no challenger beats the table's choice staged-l8 (nearest c32u4: ×0.620 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.076 (break-even ×0.614))); staged-l8: ×1.613 [85]; break-even ×1.597 [85]
 *   - i4 g32 n256 k5120 (case i4g32-n256-k5120): one steady record: keeps staged-l32 (the default's: no row (c32u4)) (no challenger beats the table's choice staged-l32 (nearest c32u4: ×0.109 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.067 (break-even ×0.108))); staged-l32: ×9.215 [85]; break-even ×9.195 [85]
 *   - i4 g512 n2048 k2560 (case i4g512-n2048-k2560): one steady record: keeps staged-l16 with row blocks of 2 (the default's: parallel-l4) (no challenger beats the table's choice staged-l16 (nearest staged-l32: ×0.828 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.827))); staged-l32: ×2.017 [1], ×2.019 [2]; break-even ×2.016 [1], ×2.017 [2]
 *   - i4 g512 n512 k2560 (case i4g512-n512-k2560): one steady record: keeps staged-l32 (the default's: parallel-l32) (no challenger beats the table's choice staged-l32 (nearest staged-l16: ×0.911 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.067 (break-even ×0.909))); staged-l32: ×2.679 [1], ×2.679 [2], ×2.661 [85]; break-even ×2.678 [1], ×2.671 [2], ×2.659 [85]
 *   - i4 g2048 n2560 k2048 (case i4g2048-n2560-k2048): one steady record: keeps packed-l32 (the default takes packed activations, whose kernels the sweep does not measure)
 *   - i4 g512 n10240 k2560 (case i4g512-n10240-k2560): one steady record: keeps staged-l16 with row blocks of 2 (the default's: parallel-l4) (no challenger beats the table's choice staged-l16 (nearest staged-l4: ×0.964 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.068 (break-even ×0.961))); staged-l4: ×1.750 [1], ×1.748 [2]; break-even ×1.748 [1], ×1.745 [2]
 *   - i4 g2048 n2560 k10240 (case i4g2048-n2560-k10240): one steady record: keeps packed-l32 (the default takes packed activations, whose kernels the sweep does not measure)
 *   - i8 n256 k2560 (case i8-n256-k2560): one steady record: keeps staged-l32 (the default's: parallel-l32) (no challenger beats the table's choice staged-l32 (nearest parallel-l32: ×0.887 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.069 (break-even ×0.883))); staged-l32: ×1.127 [1], ×1.127 [2], ×1.129 [85]; break-even ×1.123 [1], ×1.126 [2], ×1.127 [85]
 *   - i8 n2560 k256 (case i8-n2560-k256): one steady record: keeps staged-l8 with row blocks of 2 (the default's: parallel-l4) (no challenger beats the table's choice staged-l8 (nearest parallel-l4: ×0.884 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.071 (break-even ×0.879))); staged-l16: ×1.218 [1], ×1.220 [2], ×1.203 [85]; break-even ×1.218 [1], ×1.218 [2], ×1.197 [85]
 *   - i4 g512 n4096 k2560 (case i4g512-n4096-k2560): one steady record: keeps staged-l16 with row blocks of 2 (the default's: parallel-l4) (no challenger beats the table's choice staged-l16 (nearest staged-l32: ×0.797 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.067 (break-even ×0.796))); staged-l32: ×1.476 [1]; break-even ×1.474 [1]
 *   - i4 g512 n1024 k2560 (case i4g512-n1024-k2560): one steady record: keeps staged-l32 (the default's: parallel-l32) (no challenger beats the table's choice staged-l32 (nearest parallel-l32: ×0.223 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.065 (break-even ×0.223))); staged-l32: ×4.478 [1], ×4.479 [2], ×4.410 [85]; break-even ×4.477 [1], ×4.475 [2], ×4.409 [85]
 *   - i4 g4096 n2560 k4096 (case i4g4096-n2560-k4096): one steady record: keeps packed-l32 (the default takes packed activations, whose kernels the sweep does not measure)
 *   - i2 n262144 k2560 (case i2-n262144-k2560): one steady record: keeps staged-l2 with row blocks of 8 (the default's: no row (c32u4)) (no challenger beats the table's choice staged-l2 (nearest staged-l4: ×0.970 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.071 (break-even ×0.965))); staged-l2: ×1.571 [85]; break-even ×1.540 [85]
 *   - i4 g32 n15360 k3840 (case i4g32-n15360-k3840): one steady record: keeps staged-l16 with row blocks of 4 (the default's: parallel-l4) (no challenger beats the table's choice staged-l16 (nearest staged-l4: ×0.985 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.983))); staged-l4: ×1.694 [1], ×1.691 [2]; break-even ×1.689 [1], ×1.688 [2]
 *   - i4 g32 n8192 k3840 (case i4g32-n8192-k3840): one steady record: keeps staged-l8 with row blocks of 2 (the default's: parallel-l4) (no challenger beats the table's choice staged-l8 (nearest staged-l4: ×0.908 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.907))); staged-l4: ×1.575 [1], ×1.574 [2]; break-even ×1.575 [1], ×1.573 [2]
 *   - i4 g32 n4096 k3840 (case i4g32-n4096-k3840): one steady record: keeps parallel-l4 with row blocks of 2 (no candidate qualifies (nearest staged-l8: staged-l8r4 has no time at M=4 in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, which timed it at M=1 (a parallel row serves M = 1 to 8))); staged-l8: ×1.852 [1], ×1.856 [2], ×1.851 [85]; break-even ×1.851 [1], ×1.854 [2], ×1.849 [85]
 *   - i4 g32 n2048 k3840 (case i4g32-n2048-k3840): one steady record: keeps parallel-l4 with row blocks of 2 (no candidate qualifies (nearest staged-l16: staged-l16r2 has no time at M=4 in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, which timed it at M=1 (a parallel row serves M = 1 to 8))); staged-l16: ×2.559 [1], ×2.559 [2], ×2.553 [85]; break-even ×2.556 [1], ×2.557 [2], ×2.549 [85]
 *   - i4 g32 n512 k3840 (case i4g32-n512-k3840): one steady record: keeps parallel-l32 with row blocks of 2 (no candidate qualifies (nearest staged-l32: staged-l32 is slower than the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json at M=4 (×0.993))); staged-l32: ×2.962 [1], ×2.972 [2], ×2.950 [85]; break-even ×2.961 [1], ×2.971 [2], ×2.939 [85]
 *   - i4 g32 n3840 k4096 (case i4g32-n3840-k4096): one steady record: keeps staged-l16 with row blocks of 4 (the default's: staged-l32) (no challenger beats the table's choice staged-l16 (nearest staged-l32: ×0.829 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.828))); staged-l16: ×1.207 [1], ×1.205 [2], ×1.194 [85]; break-even ×1.205 [1], ×1.200 [2], ×1.181 [85]
 *   - i4 g32 n3840 k8192 (case i4g32-n3840-k8192): one steady record: keeps staged-l16 with row blocks of 4 (the default's: staged-l32 with row blocks of 2) (no challenger beats the table's choice staged-l16 (nearest staged-l32: ×0.849 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.848))); staged-l16: ×1.178 [1], ×1.179 [2], ×1.165 [85]; break-even ×1.177 [1], ×1.177 [2], ×1.149 [85]
 *   - i4 g32 n3840 k15360 (case i4g32-n3840-k15360): one steady record: keeps staged-l16 with row blocks of 4 (the default's: staged-l32) (no challenger beats the table's choice staged-l16 (nearest staged-l32: ×0.879 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.070 (break-even ×0.875))); staged-l16: ×1.137 [1], ×1.146 [2], ×1.128 [85]; break-even ×1.132 [1], ×1.145 [2], ×1.110 [85]
 *   - i4 g32 n262144 k3840 (case i4g32-n262144-k3840): one steady record: keeps staged-l8 with row blocks of 8 (the default's: parallel-l16) (no challenger beats the table's choice staged-l8 (nearest staged-l16: ×0.990 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.069 (break-even ×0.985))); staged-l16: ×3.509 [1], ×3.481 [2]; break-even ×3.495 [1], ×3.472 [2]
 *   - i4 g32 n1024 k7680 (case i4g32-n1024-k7680): one steady record: keeps staged-l32 (no candidate was timed at M=1 by a steady record)
 *   - i4 g32 n4096 k1024 (case i4g32-n4096-k1024): one steady record: keeps staged-l16 with row blocks of 2 (the default's: no row (c32u4)) (no challenger beats the table's choice staged-l16 (nearest staged-l8: ×0.936 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.066 (break-even ×0.934))); staged-l16: ×2.677 [85]; break-even ×2.674 [85]
 *   - i4 g32 n1024 k4096 (case i4g32-n1024-k4096): one steady record: keeps staged-l32 (no candidate was timed at M=1 by a steady record)
 *   - i4 g32 n8192 k1024 (case i4g32-n8192-k1024): one steady record: keeps staged-l8 with row blocks of 2 (the default's: no row (c32u4)) (no challenger beats the table's choice staged-l8 (nearest staged-l16: ×0.978 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.077 (break-even ×0.968))); staged-l8: ×2.286 [85]; break-even ×2.285 [85]
 *   - i4 g32 n1024 k8192 (case i4g32-n1024-k8192): one steady record: keeps staged-l32 (no candidate was timed at M=1 by a steady record)
 *   - i4 g32 n3840 k1024 (case i4g32-n3840-k1024): one steady record: keeps staged-l16 with row blocks of 2 (the default's: no row (c32u4)) (no challenger beats the table's choice staged-l16 (nearest c32u4: ×0.352 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json, under its bar ×1.071 (break-even ×0.350))); staged-l16: ×2.843 [85]; break-even ×2.826 [85]
 *   - i4 g32 n262144 k1024 (case i4g32-n262144-k1024): one steady record: staged-l4 with row blocks of 4 (the default's: no row (c32u4)) -> staged-l4 with row blocks of 8 (×1.531 [85]; break-even ×1.506 [85]); at the other row counts: ×1.673 [85] M=4, ×1.753 [85] M=8
 *   - i4 g32 n8192 k2816 (case i4g32-n8192-k2816): one steady record: keeps parallel-l4 with row blocks of 8 (the default's: parallel-l4 with row blocks of 4) (no candidate qualifies (nearest staged-l8: staged-l8r2 is slower than the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-27T18-37-33.json at M=4 (×0.941))); staged-l8: ×1.720 [1], ×1.717 [2], ×1.731 [85]; break-even ×1.713 [1], ×1.712 [2], ×1.723 [85]
 *   - i4 g32 n4096 k2816 (case i4g32-n4096-k2816): one steady record: keeps parallel-l4 with row blocks of 2 (no candidate qualifies (nearest staged-l8: staged-l8r4 has no time at M=4 in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, which timed it at M=1 (a parallel row serves M = 1 to 8))); staged-l8: ×1.807 [1], ×1.816 [2], ×1.817 [85]; break-even ×1.807 [1], ×1.814 [2], ×1.812 [85]
 *   - i4 g32 n2048 k2816 (case i4g32-n2048-k2816): one steady record: keeps parallel-l4 with row blocks of 2 (no candidate qualifies (nearest staged-l16: staged-l16r2 has no time at M=4 in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, which timed it at M=1 (a parallel row serves M = 1 to 8))); staged-l16: ×2.386 [1], ×2.385 [2], ×2.393 [85]; break-even ×2.383 [1], ×2.379 [2], ×2.390 [85]
 *   - i4 g32 n2112 k2816 (case i4g32-n2112-k2816): one steady record: keeps parallel-l4 with row blocks of 2 (no candidate qualifies (nearest staged-l16: staged-l16r2 has no time at M=4 in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, which timed it at M=1 (a parallel row serves M = 1 to 8))); staged-l16: ×2.386 [1], ×2.394 [2], ×2.385 [85]; break-even ×2.385 [1], ×2.392 [2], ×2.381 [85]
 *   - i4 g32 n1024 k2816 (case i4g32-n1024-k2816): one steady record: keeps staged-l32 (the default's: parallel-l32) (no challenger beats the table's choice staged-l32 (nearest staged-l16: ×0.851 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.067 (break-even ×0.849))); staged-l32: ×4.655 [1], ×4.629 [2], ×4.642 [85]; break-even ×4.649 [1], ×4.627 [2], ×4.628 [85]
 *   - i4 g32 n128 k2816 (case i4g32-n128-k2816): one steady record: keeps staged-l32 (the default's: parallel-l32) (no challenger beats the table's choice staged-l32 (nearest parallel-l32: ×0.546 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.067 (break-even ×0.545))); staged-l32: ×1.833 [1], ×1.840 [2], ×1.843 [85]; break-even ×1.829 [1], ×1.839 [2], ×1.840 [85]
 *   - i4 g32 n2816 k4096 (case i4g32-n2816-k4096): one steady record: keeps staged-l16 with row blocks of 2 (the default's: staged-l32) (no challenger beats the table's choice staged-l16 (nearest staged-l32: ×0.893 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.066 (break-even ×0.892))); staged-l16: ×1.120 [1], ×1.124 [2], ×1.120 [85]; break-even ×1.118 [1], ×1.122 [2], ×1.115 [85]
 *   - i4 g32 n2816 k8192 (case i4g32-n2816-k8192): one steady record: keeps staged-l16 (the default's: staged-l32) (no challenger beats the table's choice staged-l16 (nearest staged-l32: ×0.897 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.069 (break-even ×0.894))); staged-l16: ×1.114 [1], ×1.108 [2], ×1.100 [85]; break-even ×1.110 [1], ×1.106 [2], ×1.083 [85]
 *   - i4 g32 n2816 k2112 (case i4g32-n2816-k2112): one steady record: keeps staged-l16 with row blocks of 2 (the default's: staged-l32 with row blocks of 2) (no challenger beats the table's choice staged-l16 (nearest staged-l32: ×0.835 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.068 (break-even ×0.832))); staged-l16: ×1.197 [1], ×1.206 [2], ×1.200 [85]; break-even ×1.194 [1], ×1.205 [2], ×1.200 [85]
 *   - i4 g32 n262144 k2816 (case i4g32-n262144-k2816): one steady record: keeps staged-l8 with row blocks of 4 (the default's: parallel-l4) (no challenger beats the table's choice staged-l8 (nearest staged-l16: ×0.972 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T03-12-30.json, under its bar ×1.068 (break-even ×0.969))); staged-l16: ×1.278 [1], ×1.275 [2]; break-even ×1.276 [1], ×1.274 [2]
 *   - bf16 n8960 k1536 (case bf16-n8960-k1536): one steady record: keeps parallel-l8 (the default's: no row (c16u8)) (no challenger beats the table's choice parallel-l8 (nearest c16u8: ×0.266 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.066 (break-even ×0.266))); parallel-l8: ×3.759 [35], ×3.765 [71], ×3.778 [83], ×3.797 [84], ×3.766 [85]; break-even ×3.758 [35], ×3.765 [71], ×3.769 [83], ×3.785 [84], ×3.753 [85]
 *   - bf16 n2048 k1536 (case bf16-n2048-k1536): one steady record: keeps parallel-l16 (no candidate qualifies (nearest staged-l32: ×1.009 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.069 (break-even ×1.005))); staged-l32: ×1.009 [35], ×1.014 [71], ×1.010 [83], ×1.006 [84], ×1.008 [85]; break-even ×1.005 [35], ×1.014 [71], ×1.009 [83], ×0.997 [84], ×1.005 [85]
 *   - bf16 n256 k1536 (case bf16-n256-k1536): one steady record: keeps parallel-l32 (no candidate was timed at M=1 by a steady record)
 *   - bf16 n1536 k2048 (case bf16-n1536-k2048): one steady record: keeps staged-l32 (the default's: no row (c16u8)) (no challenger beats the table's choice staged-l32 (nearest c16u8: ×0.248 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.067 (break-even ×0.247))); staged-l32: ×4.036 [35], ×4.026 [71], ×4.056 [83], ×4.042 [84], ×4.067 [85]; break-even ×4.030 [35], ×4.021 [71], ×4.035 [83], ×4.028 [84], ×4.061 [85]
 *   - bf16 n6144 k1536 (case bf16-n6144-k1536): one steady record: keeps parallel-l8 (no candidate qualifies (nearest staged-l16: ×0.981 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.067 (break-even ×0.979))); staged-l16: ×0.981 [35], ×0.975 [71], ×0.986 [83], ×0.975 [84], ×0.999 [85]; break-even ×0.979 [35], ×0.968 [71], ×0.985 [83], ×0.972 [84], ×0.998 [85]
 *   - bf16 n1536 k6144 (case bf16-n1536-k6144): one steady record: keeps parallel-l16 (no candidate qualifies (nearest staged-l32: staged-l32 has no time at M=4 in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, which timed it at M=1 (a parallel row serves M = 1 to 8))); staged-l32: ×1.077 [35], ×1.080 [71], ×1.079 [83], ×1.079 [84], ×1.078 [85]; break-even ×1.074 [35], ×1.078 [71], ×1.077 [83], ×1.076 [84], ×1.077 [85]
 *   - bf16 n1536 k256 (case bf16-n1536-k256): one steady record: keeps parallel-l8 (no candidate qualifies (nearest parallel-l16: ×1.061 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.068 (break-even ×1.059))); parallel-l16: ×1.061 [35], ×1.079 [71], ×1.090 [83], ×1.071 [84], ×1.076 [85]; break-even ×1.059 [35], ×1.059 [71], ×1.083 [83], ×1.063 [84], ×1.072 [85]
 *   - bf16 n4096 k1536 (case bf16-n4096-k1536): one steady record: keeps parallel-l8 (no candidate qualifies (nearest staged-l16: ×0.900 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.066 (break-even ×0.899))); staged-l16: ×0.900 [35], ×0.892 [71], ×0.901 [83], ×0.900 [84]; break-even ×0.899 [35], ×0.892 [71], ×0.897 [83], ×0.897 [84]
 *   - bf16 n512 k1536 (case bf16-n512-k1536): one steady record: keeps parallel-l16 (no candidate qualifies (nearest parallel-l32: parallel-l32 is slower than the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-07-53.json at M=4 (×0.662))); parallel-l32: ×1.194 [35], ×1.179 [71], ×1.170 [83], ×1.174 [84], ×1.180 [85]; break-even ×1.192 [35], ×1.178 [71], ×1.165 [83], ×1.170 [84], ×1.178 [85]
 *   - bf16 n1536 k4096 (case bf16-n1536-k4096): one steady record: keeps staged-l32 (no candidate qualifies (nearest parallel-l16: ×0.946 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.067 (break-even ×0.945))); parallel-l16: ×0.946 [35], ×0.947 [71], ×0.945 [83], ×0.946 [84], ×0.944 [85]; break-even ×0.945 [35], ×0.944 [71], ×0.943 [83], ×0.945 [84], ×0.941 [85]
 *   - bf16 n12288 k1536 (case bf16-n12288-k1536): one steady record: keeps parallel-l8 (the default's: no row (c16u8)) (no challenger beats the table's choice parallel-l8 (nearest c16u8: ×0.245 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.066 (break-even ×0.244))); parallel-l8: ×4.088 [35], ×4.070 [71], ×4.086 [83], ×4.105 [84], ×4.094 [85]; break-even ×4.084 [35], ×4.069 [71], ×4.079 [83], ×4.093 [84], ×4.086 [85]
 *   - bf16 n1536 k12288 (case bf16-n1536-k12288): one steady record: keeps parallel-l16 (no candidate qualifies (nearest staged-l32: staged-l32 has no time at M=4 in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, which timed it at M=1 (a parallel row serves M = 1 to 8))); staged-l32: ×1.088 [35], ×1.092 [71], ×1.091 [83], ×1.087 [84], ×1.092 [85]; break-even ×1.087 [35], ×1.090 [71], ×1.084 [83], ×1.082 [84], ×1.090 [85]
 *   - bf16 n262144 k1536 (case bf16-n262144-k1536): one steady record: keeps no row (c32u4) (no candidate qualifies (nearest parallel-l16: parallel-l16 has no time at M=4 in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-19T12-43-27.json, which timed it at M=1 (a parallel row serves M = 1 to 8))); parallel-l16: ×1.524 [83], ×1.531 [84], ×1.522 [85]; break-even ×1.520 [83], ×1.528 [84], ×1.521 [85]
 *   - bf16 n10752 k2560 (case bf16-n10752-k2560): one steady record: keeps no row (c16u8) (no candidate qualifies (nearest parallel-l8: parallel-l8 has no time at M=4 in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, which timed it at M=1 (a parallel row serves M = 1 to 8))); parallel-l8: ×2.016 [35], ×1.988 [71], ×2.056 [83], ×2.056 [84], ×2.040 [85]; break-even ×2.013 [35], ×1.986 [71], ×2.043 [83], ×2.051 [84], ×2.035 [85]
 *   - bf16 n2048 k2560 (case bf16-n2048-k2560): one steady record: keeps staged-l32 (no candidate qualifies (nearest parallel-l16: ×0.947 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.067 (break-even ×0.945))); parallel-l16: ×0.947 [35], ×0.948 [71], ×0.941 [83], ×0.944 [84], ×0.946 [85]; break-even ×0.945 [35], ×0.944 [71], ×0.937 [83], ×0.943 [84], ×0.945 [85]
 *   - bf16 n512 k2560 (case bf16-n512-k2560): one steady record: keeps parallel-l32 (no candidate qualifies (nearest parallel-l16: ×0.801 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.070 (break-even ×0.798))); parallel-l16: ×0.801 [35], ×0.805 [71], ×0.805 [83], ×0.811 [84]; break-even ×0.798 [35], ×0.805 [71], ×0.801 [83], ×0.811 [84]
 *   - bf16 n256 k2560 (case bf16-n256-k2560): one steady record: keeps parallel-l32 (no candidate was timed at M=1 by a steady record)
 *   - bf16 n2560 k2048 (case bf16-n2560-k2048): one steady record: keeps parallel-l8 (no candidate qualifies (nearest staged-l32: staged-l32 is slower than the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T13-07-53.json at M=4 (×0.763))); staged-l32: ×1.149 [35], ×1.140 [71], ×1.143 [83], ×1.141 [84], ×1.148 [85]; break-even ×1.142 [35], ×1.139 [71], ×1.134 [83], ×1.139 [84], ×1.147 [85]
 *   - bf16 n10240 k2560 (case bf16-n10240-k2560): one steady record: keeps staged-l16 (the default's: no row (c32u4)) (no challenger beats the table's choice staged-l16 (nearest c32u4: ×0.349 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.072 (break-even ×0.347))); staged-l16: ×2.865 [35], ×2.856 [71], ×3.105 [83], ×3.185 [84], ×2.882 [85]; break-even ×2.846 [35], ×2.833 [71], ×3.087 [83], ×3.159 [84], ×2.858 [85]
 *   - bf16 n2560 k10240 (case bf16-n2560-k10240): one steady record: keeps parallel-l16 (no candidate qualifies (nearest staged-l32: ×1.027 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T14-28-44.json, under its bar ×1.066 (break-even ×1.026))); staged-l32: ×1.103 [35], ×1.027 [71], ×1.152 [83], ×1.156 [84], ×1.078 [85]; break-even ×1.099 [35], ×1.026 [71], ×1.149 [83], ×1.147 [84], ×1.077 [85]
 *   - bf16 n2560 k256 (case bf16-n2560-k256): one steady record: keeps parallel-l8 (the default's: no row (c16u16)) (no challenger beats the table's choice parallel-l8 (nearest c16u16: ×0.475 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.068 (break-even ×0.473))); parallel-l8: ×2.107 [35], ×2.092 [71], ×2.071 [83], ×2.088 [84], ×2.065 [85]; break-even ×2.101 [35], ×2.090 [71], ×2.050 [83], ×2.077 [84], ×2.063 [85]
 *   - bf16 n4096 k2560 (case bf16-n4096-k2560): one steady record: keeps parallel-l8 (no candidate qualifies (nearest staged-l16: ×0.899 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.067 (break-even ×0.897))); staged-l16: ×0.899 [35], ×0.919 [71], ×0.911 [83], ×0.912 [84]; break-even ×0.897 [35], ×0.919 [71], ×0.907 [83], ×0.909 [84]
 *   - bf16 n1024 k2560 (case bf16-n1024-k2560): one steady record: keeps parallel-l16 (no candidate qualifies (nearest staged-l32: ×0.989 against the default's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.067 (break-even ×0.987))); staged-l32: ×0.989 [35], ×0.976 [71], ×0.978 [83], ×0.982 [84], ×0.978 [85]; break-even ×0.987 [35], ×0.974 [71], ×0.975 [83], ×0.979 [84], ×0.972 [85]
 *   - bf16 n2560 k4096 (case bf16-n2560-k4096): one steady record: keeps staged-l32 (the default's: parallel-l16) (no challenger beats the table's choice staged-l32 (nearest parallel-l16: ×0.807 against the table's choice in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-18T12-58-03.json, under its bar ×1.069 (break-even ×0.804))); staged-l32: ×1.239 [35], ×1.232 [71], ×1.228 [83], ×1.234 [84], ×1.236 [85]; break-even ×1.235 [35], ×1.232 [71], ×1.222 [83], ×1.230 [84], ×1.233 [85]
 *   - bf16 n262144 k2560 (case bf16-n262144-k2560): one steady record: keeps no row (c32u4) (no candidate qualifies (nearest staged-l16: staged-l16 has no time at M=4 in outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/gemv-sweep_2026-11-19T12-43-27.json, which timed it at M=1 (a parallel row serves M = 1 to 8))); staged-l16: ×1.593 [83], ×1.585 [84], ×1.584 [85]; break-even ×1.592 [83], ×1.572 [84], ×1.581 [85]
 * - rowsThreadTarget: keeps 16384 (the full and row-blocks sets measure the row-block heights per case and row count, but the field is one thread target for every shape, and no rule turns the heights into it)
 * - GEMV decisions that change at ×1.030 (GEMV_LOWEST_MARGIN, re-decided from this output): 15
 *   - sequential.shapes i4 n1536 k256 (i4g32-n1536-k256): c32u4 -> c16u8
 *   - sequential.shapes i4 n12288 k1536 (i4g32-n12288-k1536): c32u4 -> c32u8
 *   - sequential.shapes i4 n262144 k1536 (i4g32-n262144-k1536): c32u4 -> c32u16
 *   - sequential.shapes i4 n2048 k256 (i4g32-n2048-k256): c32u4 -> c16u8
 *   - sequential.shapes i4 n10752 k2560 (i4g32-n10752-k2560): c32u4 -> c32u8
 *   - sequential.shapes i4 n10240 k2560 (i4g32-n10240-k2560, i4g512-n10240-k2560): c32u4 -> c32u8
 *   - sequential.shapes i4 n2560 k256 (i4g32-n2560-k256): c32u4 -> c32u8
 *   - sequential.shapes i4 n262144 k3840 (i4g32-n262144-k3840): c32u4 -> c128u16
 *   - sequential.shapes bf16 n8960 k1536 (bf16-n8960-k1536): c16u8 -> c32u16
 *   - sequential.shapes bf16 n2048 k1536 (bf16-n2048-k1536): c16u16 -> c16u8
 *   - sequential.shapes bf16 n1536 k6144 (bf16-n1536-k6144): c16u16 -> c16u8
 *   - sequential.shapes bf16 n1536 k4096 (bf16-n1536-k4096): c16u16 -> c16u8
 *   - sequential.shapes bf16 n1536 k12288 (bf16-n1536-k12288): c16u16 -> c16u8
 *   - parallelShapes i4 g32 n2560 k4096 (i4g32-n2560-k4096): staged-l32 with row blocks of 2 -> staged-l32
 *   - parallelShapes i4 g32 n262144 k2816 (i4g32-n262144-k2816): staged-l8 with row blocks of 4 -> staged-l8 with row blocks of 8
 */
import type { GeometryProfile } from "../geometry-profile.ts";

export const NVIDIA_BLACKWELL: GeometryProfile = {
  id: "nvidia-blackwell",
  match: { vendor: "nvidia", architecture: "blackwell" },
  gemmRows: [
    { maxRows: 16, geometry: { regM: 1, regN: 4, wgX: 4, wgY: 16 } },
    { maxRows: 32, geometry: { regM: 1, regN: 4, wgX: 4, wgY: 16 } },
    { maxRows: 64, geometry: { regM: 1, regN: 4, wgX: 4, wgY: 16 } },
    { maxRows: 128, geometry: { regM: 4, regN: 4, wgX: 8, wgY: 16, form: "tas-tb-un" } },
    { maxRows: 256, geometry: { regM: 4, regN: 4, wgX: 16, wgY: 16, form: "tb-un" } },
    { maxRows: 512, geometry: { regM: 4, regN: 4, wgX: 16, wgY: 16, form: "tas-tb-un" } },
    {
      maxRows: Number.POSITIVE_INFINITY,
      geometry: { regM: 8, regN: 8, wgX: 16, wgY: 16, form: "tb-un" },
    },
  ],
  attention: {
    qk: { regM: 8, regN: 8, wgX: 16, wgY: 16 },
    pv: { regM: 8, regN: 8, wgX: 16, wgY: 16 },
  },
  conv2d: {
    rows64: { regM: 8, regN: 4, wgX: 16, wgY: 8, form: "tas-tb-un", decode: "counter" },
    rows32: { regM: 4, regN: 4, wgX: 16, wgY: 8, form: "tas-tb-un", decode: "counter" },
  },
  i8a8: {
    linear: [
      { maxRows: 256, geometry: { regM: 4, regN: 4, wgX: 16, wgY: 8, tileK: 32 } },
      {
        maxRows: 512,
        geometry: { regM: 16, regN: 4, wgX: 16, wgY: 8, tileK: 64, skeleton: "vec4" },
      },
      {
        maxRows: Number.POSITIVE_INFINITY,
        geometry: { regM: 16, regN: 4, wgX: 16, wgY: 8, tileK: 64, skeleton: "vec4" },
      },
    ],
    attentionQk: { regM: 8, regN: 4, wgX: 16, wgY: 8, tileK: 16 },
    attentionPv: { regM: 4, regN: 8, wgX: 16, wgY: 16, tileK: 32 },
    conv3d: { regM: 8, regN: 4, wgX: 16, wgY: 8, tileK: 16 },
  },
  linearGemv: {
    sequential: {
      variant: { cols: 32, unroll: 4 },
      shapes: [
        { storage: "bf16", n: 8960, k: 1536, variant: { cols: 16, unroll: 8 } },
        { storage: "bf16", n: 2048, k: 1536, variant: { cols: 16, unroll: 16 } },
        { storage: "bf16", n: 256, k: 1536, variant: { cols: 16, unroll: 16 } },
        { storage: "bf16", n: 1536, k: 2048, variant: { cols: 16, unroll: 8 } },
        { storage: "bf16", n: 6144, k: 1536, variant: { cols: 16, unroll: 8 } },
        { storage: "bf16", n: 1536, k: 6144, variant: { cols: 16, unroll: 16 } },
        { storage: "bf16", n: 1536, k: 256, variant: { cols: 16, unroll: 8 } },
        { storage: "bf16", n: 4096, k: 1536, variant: { cols: 16, unroll: 16 } },
        { storage: "bf16", n: 512, k: 1536, variant: { cols: 16, unroll: 16 } },
        { storage: "bf16", n: 1536, k: 4096, variant: { cols: 16, unroll: 16 } },
        { storage: "bf16", n: 12288, k: 1536, variant: { cols: 16, unroll: 8 } },
        { storage: "bf16", n: 1536, k: 12288, variant: { cols: 16, unroll: 16 } },
        { storage: "bf16", n: 10752, k: 2560, variant: { cols: 16, unroll: 8 } },
        { storage: "bf16", n: 2048, k: 2560, variant: { cols: 16, unroll: 8 } },
        { storage: "bf16", n: 512, k: 2560, variant: { cols: 16, unroll: 16 } },
        { storage: "bf16", n: 256, k: 2560, variant: { cols: 16, unroll: 16 } },
        { storage: "bf16", n: 2560, k: 2048, variant: { cols: 16, unroll: 8 } },
        { storage: "bf16", n: 2560, k: 10240, variant: { cols: 16, unroll: 8 } },
        { storage: "bf16", n: 2560, k: 256, variant: { cols: 16, unroll: 16 } },
        { storage: "bf16", n: 4096, k: 2560, variant: { cols: 16, unroll: 16 } },
        { storage: "bf16", n: 1024, k: 2560, variant: { cols: 16, unroll: 16 } },
        { storage: "bf16", n: 2560, k: 4096, variant: { cols: 16, unroll: 8 } },
        { storage: "i4", n: 1536, k: 2048, variant: { cols: 16, unroll: 8 } },
        { storage: "i4", n: 4096, k: 1536, variant: { cols: 32, unroll: 8 } },
        { storage: "i4", n: 512, k: 1536, variant: { cols: 16, unroll: 8 } },
        { storage: "i4", n: 1536, k: 4096, variant: { cols: 16, unroll: 8 } },
        { storage: "i4", n: 1536, k: 12288, variant: { cols: 32, unroll: 8 } },
        { storage: "i4", n: 256, k: 3072, variant: { cols: 32, unroll: 8 } },
        { storage: "i4", n: 256, k: 2048, variant: { cols: 32, unroll: 8 } },
        { storage: "i8", n: 256, k: 3072, variant: { cols: 16, unroll: 16 } },
        { storage: "i8", n: 1024, k: 256, variant: { cols: 16, unroll: 16 } },
        { storage: "i8", n: 256, k: 1024, variant: { cols: 16, unroll: 16 } },
        { storage: "i8", n: 2048, k: 256, variant: { cols: 16, unroll: 16 } },
        { storage: "i8", n: 256, k: 2048, variant: { cols: 16, unroll: 16 } },
        { storage: "i8", n: 256, k: 1536, variant: { cols: 16, unroll: 16 } },
        { storage: "i8", n: 1536, k: 256, variant: { cols: 16, unroll: 16 } },
        { storage: "i4", n: 512, k: 2560, variant: { cols: 16, unroll: 8 } },
        { storage: "i4", n: 256, k: 2560, variant: { cols: 16, unroll: 8 } },
        { storage: "i4", n: 2560, k: 10240, variant: { cols: 16, unroll: 8 } },
        { storage: "i4", n: 4096, k: 2560, variant: { cols: 32, unroll: 8 } },
        { storage: "i4", n: 1024, k: 2560, variant: { cols: 16, unroll: 8 } },
        { storage: "i4", n: 256, k: 5120, variant: { cols: 16, unroll: 8 } },
        { storage: "i8", n: 256, k: 2560, variant: { cols: 16, unroll: 16 } },
        { storage: "i8", n: 2560, k: 256, variant: { cols: 16, unroll: 16 } },
        { storage: "i4", n: 8192, k: 3840, variant: { cols: 32, unroll: 8 } },
        { storage: "i4", n: 4096, k: 3840, variant: { cols: 32, unroll: 8 } },
        { storage: "i4", n: 2048, k: 3840, variant: { cols: 32, unroll: 8 } },
        { storage: "i4", n: 512, k: 3840, variant: { cols: 16, unroll: 8 } },
        { storage: "i4", n: 3840, k: 4096, variant: { cols: 32, unroll: 8 } },
        { storage: "i4", n: 3840, k: 8192, variant: { cols: 32, unroll: 8 } },
        { storage: "i4", n: 3840, k: 15360, variant: { cols: 32, unroll: 8 } },
        { storage: "i4", n: 1024, k: 7680, variant: { cols: 16, unroll: 8 } },
        { storage: "i4", n: 1024, k: 4096, variant: { cols: 16, unroll: 8 } },
        { storage: "i4", n: 1024, k: 8192, variant: { cols: 16, unroll: 8 } },
        { storage: "i4", n: 8192, k: 2816, variant: { cols: 32, unroll: 8 } },
        { storage: "i4", n: 4096, k: 2816, variant: { cols: 32, unroll: 8 } },
        { storage: "i4", n: 2048, k: 2816, variant: { cols: 32, unroll: 8 } },
        { storage: "i4", n: 1024, k: 2816, variant: { cols: 16, unroll: 8 } },
        { storage: "i4", n: 128, k: 2816, variant: { cols: 16, unroll: 8 } },
        { storage: "i4", n: 2816, k: 4096, variant: { cols: 16, unroll: 8 } },
        { storage: "i4", n: 2816, k: 8192, variant: { cols: 16, unroll: 8 } },
        { storage: "i4", n: 2816, k: 2112, variant: { cols: 32, unroll: 8 } },
        { storage: "i4", n: 262144, k: 2816, variant: { cols: 32, unroll: 16 } },
        { storage: "i4", n: 8960, k: 1536, variant: { cols: 32, unroll: 8 } },
        { storage: "i4", n: 256, k: 1536, variant: { cols: 32, unroll: 8 } },
        { storage: "i4", n: 6144, k: 1536, variant: { cols: 32, unroll: 8 } },
        { storage: "i4", n: 1536, k: 6144, variant: { cols: 16, unroll: 8 } },
        { storage: "i4", n: 1024, k: 256, variant: { cols: 16, unroll: 8 } },
        { storage: "i4", n: 256, k: 1024, variant: { cols: 32, unroll: 8 } },
        { storage: "i8", n: 256, k: 5120, variant: { cols: 16, unroll: 16 } },
        { storage: "i4", n: 262144, k: 2560, variant: { cols: 32, unroll: 16 } },
        { storage: "i4", n: 4096, k: 1024, variant: { cols: 32, unroll: 8 } },
        { storage: "i4", n: 8192, k: 1024, variant: { cols: 32, unroll: 8 } },
        { storage: "i4", n: 3840, k: 1024, variant: { cols: 32, unroll: 8 } },
        { storage: "i4", n: 2112, k: 2816, variant: { cols: 16, unroll: 8 } },
      ],
    },
    rowsThreadTarget: 16384,
    parallelShapes: [
      {
        storage: "i4",
        n: 8960,
        k: 1536,
        group: 32,
        lanes: 4,
        packedActivations: false,
        rowBlock: 8,
      },
      {
        storage: "i4",
        n: 2048,
        k: 1536,
        group: 32,
        lanes: 4,
        packedActivations: false,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 256,
        k: 1536,
        group: 32,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i4",
        n: 1536,
        k: 2048,
        group: 32,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i4",
        n: 6144,
        k: 1536,
        group: 32,
        lanes: 4,
        packedActivations: false,
        rowBlock: 4,
      },
      {
        storage: "i4",
        n: 1536,
        k: 6144,
        group: 32,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i4",
        n: 1536,
        k: 256,
        group: 32,
        lanes: 8,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 4096,
        k: 1536,
        group: 32,
        lanes: 4,
        packedActivations: false,
        rowBlock: 4,
      },
      {
        storage: "i4",
        n: 512,
        k: 1536,
        group: 32,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i4",
        n: 1536,
        k: 4096,
        group: 32,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i4",
        n: 12288,
        k: 1536,
        group: 32,
        lanes: 4,
        packedActivations: false,
        rowBlock: 4,
      },
      {
        storage: "i4",
        n: 1536,
        k: 12288,
        group: 32,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i8",
        n: 262144,
        k: 1536,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 8,
      },
      {
        storage: "i4",
        n: 2048,
        k: 1536,
        group: 512,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 256,
        k: 1536,
        group: 512,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      { storage: "i4", n: 1536, k: 2048, group: 2048, lanes: 32, packedActivations: true },
      {
        storage: "i4",
        n: 6144,
        k: 1536,
        group: 512,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      { storage: "i4", n: 1536, k: 6144, group: 2048, lanes: 32, packedActivations: true },
      {
        storage: "i8",
        n: 256,
        k: 1536,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      { storage: "i8", n: 1536, k: 256, lanes: 4, packedActivations: false },
      {
        storage: "i4",
        n: 4096,
        k: 1536,
        group: 512,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 512,
        k: 1536,
        group: 512,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      { storage: "i4", n: 1536, k: 4096, group: 4096, lanes: 32, packedActivations: true },
      {
        storage: "i2",
        n: 12288,
        k: 1536,
        lanes: 4,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 4,
      },
      { storage: "i2", n: 1536, k: 12288, lanes: 32, packedActivations: true },
      {
        storage: "i4",
        n: 10752,
        k: 2560,
        group: 32,
        lanes: 4,
        packedActivations: false,
        rowBlock: 8,
      },
      {
        storage: "i4",
        n: 2048,
        k: 2560,
        group: 32,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 512,
        k: 2560,
        group: 32,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i4",
        n: 256,
        k: 2560,
        group: 32,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i4",
        n: 2560,
        k: 2048,
        group: 32,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i4",
        n: 10240,
        k: 2560,
        group: 32,
        lanes: 4,
        packedActivations: false,
        rowBlock: 8,
      },
      {
        storage: "i4",
        n: 2560,
        k: 10240,
        group: 32,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 2560,
        k: 256,
        group: 32,
        lanes: 4,
        packedActivations: false,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 4096,
        k: 2560,
        group: 32,
        lanes: 4,
        packedActivations: false,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 1024,
        k: 2560,
        group: 32,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 2560,
        k: 4096,
        group: 32,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      {
        storage: "i8",
        n: 262144,
        k: 2560,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 8,
      },
      {
        storage: "i4",
        n: 2048,
        k: 2560,
        group: 512,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 512,
        k: 2560,
        group: 512,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      { storage: "i4", n: 2560, k: 2048, group: 2048, lanes: 32, packedActivations: true },
      {
        storage: "i4",
        n: 10240,
        k: 2560,
        group: 512,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      { storage: "i4", n: 2560, k: 10240, group: 2048, lanes: 32, packedActivations: true },
      {
        storage: "i8",
        n: 256,
        k: 2560,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i8",
        n: 2560,
        k: 256,
        lanes: 8,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 4096,
        k: 2560,
        group: 512,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 1024,
        k: 2560,
        group: 512,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      { storage: "i4", n: 2560, k: 4096, group: 4096, lanes: 32, packedActivations: true },
      {
        storage: "i4",
        n: 256,
        k: 3072,
        group: 32,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i4",
        n: 256,
        k: 1024,
        group: 32,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i4",
        n: 15360,
        k: 3840,
        group: 32,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 4,
      },
      {
        storage: "i4",
        n: 8192,
        k: 3840,
        group: 32,
        lanes: 8,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 4096,
        k: 3840,
        group: 32,
        lanes: 4,
        packedActivations: false,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 2048,
        k: 3840,
        group: 32,
        lanes: 4,
        packedActivations: false,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 512,
        k: 3840,
        group: 32,
        lanes: 32,
        packedActivations: false,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 3840,
        k: 4096,
        group: 32,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 4,
      },
      {
        storage: "i4",
        n: 3840,
        k: 8192,
        group: 32,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 4,
      },
      {
        storage: "i4",
        n: 3840,
        k: 15360,
        group: 32,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 4,
      },
      {
        storage: "i4",
        n: 262144,
        k: 3840,
        group: 32,
        lanes: 8,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 8,
      },
      {
        storage: "i4",
        n: 1024,
        k: 7680,
        group: 32,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i4",
        n: 1024,
        k: 4096,
        group: 32,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i4",
        n: 1024,
        k: 8192,
        group: 32,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i4",
        n: 8192,
        k: 2816,
        group: 32,
        lanes: 4,
        packedActivations: false,
        rowBlock: 8,
      },
      {
        storage: "i4",
        n: 4096,
        k: 2816,
        group: 32,
        lanes: 4,
        packedActivations: false,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 2048,
        k: 2816,
        group: 32,
        lanes: 4,
        packedActivations: false,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 2112,
        k: 2816,
        group: 32,
        lanes: 4,
        packedActivations: false,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 1024,
        k: 2816,
        group: 32,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i4",
        n: 128,
        k: 2816,
        group: 32,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i4",
        n: 2816,
        k: 4096,
        group: 32,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 2816,
        k: 8192,
        group: 32,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i4",
        n: 2816,
        k: 2112,
        group: 32,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 262144,
        k: 2816,
        group: 32,
        lanes: 8,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 4,
      },
      { storage: "bf16", n: 2048, k: 1536, lanes: 16, packedActivations: false },
      { storage: "bf16", n: 256, k: 1536, lanes: 32, packedActivations: false },
      { storage: "bf16", n: 6144, k: 1536, lanes: 8, packedActivations: false },
      { storage: "bf16", n: 1536, k: 6144, lanes: 16, packedActivations: false },
      { storage: "bf16", n: 1536, k: 256, lanes: 8, packedActivations: false },
      { storage: "bf16", n: 4096, k: 1536, lanes: 8, packedActivations: false },
      { storage: "bf16", n: 512, k: 1536, lanes: 16, packedActivations: false },
      {
        storage: "bf16",
        n: 1536,
        k: 4096,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      { storage: "bf16", n: 1536, k: 12288, lanes: 16, packedActivations: false },
      {
        storage: "bf16",
        n: 2048,
        k: 2560,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      { storage: "bf16", n: 512, k: 2560, lanes: 32, packedActivations: false },
      { storage: "bf16", n: 256, k: 2560, lanes: 32, packedActivations: false },
      { storage: "bf16", n: 2560, k: 2048, lanes: 8, packedActivations: false },
      { storage: "bf16", n: 2560, k: 10240, lanes: 16, packedActivations: false },
      { storage: "bf16", n: 4096, k: 2560, lanes: 8, packedActivations: false },
      { storage: "bf16", n: 1024, k: 2560, lanes: 16, packedActivations: false },
      {
        storage: "bf16",
        n: 2560,
        k: 4096,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i4",
        n: 1024,
        k: 256,
        group: 32,
        lanes: 8,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 2048,
        k: 256,
        group: 32,
        lanes: 8,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 256,
        k: 2048,
        group: 32,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i4",
        n: 262144,
        k: 256,
        group: 32,
        lanes: 4,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 8,
      },
      {
        storage: "i8",
        n: 256,
        k: 3072,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i8",
        n: 1024,
        k: 256,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      {
        storage: "i8",
        n: 256,
        k: 1024,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i8",
        n: 2048,
        k: 256,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      {
        storage: "i8",
        n: 256,
        k: 2048,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i2",
        n: 262144,
        k: 1536,
        lanes: 2,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 8,
      },
      {
        storage: "i4",
        n: 256,
        k: 5120,
        group: 32,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      {
        storage: "i2",
        n: 262144,
        k: 2560,
        lanes: 2,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 8,
      },
      {
        storage: "i4",
        n: 4096,
        k: 1024,
        group: 32,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 8192,
        k: 1024,
        group: 32,
        lanes: 8,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      {
        storage: "i4",
        n: 3840,
        k: 1024,
        group: 32,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 2,
      },
      { storage: "bf16", n: 8960, k: 1536, lanes: 8, packedActivations: false },
      {
        storage: "bf16",
        n: 1536,
        k: 2048,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      { storage: "bf16", n: 12288, k: 1536, lanes: 8, packedActivations: false },
      {
        storage: "bf16",
        n: 10240,
        k: 2560,
        lanes: 16,
        packedActivations: false,
        stagedActivations: true,
      },
      { storage: "bf16", n: 2560, k: 256, lanes: 8, packedActivations: false },
      {
        storage: "i4",
        n: 262144,
        k: 1536,
        group: 32,
        lanes: 8,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 4,
      },
      {
        storage: "i8",
        n: 256,
        k: 5120,
        lanes: 32,
        packedActivations: false,
        stagedActivations: true,
      },
      { storage: "i8", n: 262144, k: 256, lanes: 4, packedActivations: false, rowBlock: 8 },
      {
        storage: "i4",
        n: 262144,
        k: 2560,
        group: 32,
        lanes: 8,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 4,
      },
      {
        storage: "i4",
        n: 262144,
        k: 1024,
        group: 32,
        lanes: 4,
        packedActivations: false,
        stagedActivations: true,
        rowBlock: 8,
      },
    ],
  },
  provenance: {
    adapter: {
      vendor: "nvidia",
      architecture: "blackwell",
      device: "0x2c05",
      description: "NVIDIA GeForce RTX 5070 Ti",
    },
    families: {
      gemm: {
        sweep:
          "outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/geometry-sweep_2026-11-18T08-51-46.json",
        sha256: "b9c253ebc734730800b6efb5fed85c650c2926f1aa665b20f7abfb32aaf623d5",
        date: "2026-11-18T08:51:56.313Z",
        candidateSet: "quick+",
        userAgent: [
          "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36",
        ],
        kernels: "5beadfe7409496c8",
        caseSet: "e6ddd45226ab2155",
      },
      attention: {
        sweep:
          "outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/geometry-sweep_2026-11-18T08-51-46.json",
        sha256: "b9c253ebc734730800b6efb5fed85c650c2926f1aa665b20f7abfb32aaf623d5",
        date: "2026-11-18T08:51:56.313Z",
        candidateSet: "quick+",
        userAgent: [
          "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36",
        ],
        kernels: "c3f4a946ccbf1df9",
        caseSet: "9ee211cf69674928",
      },
      conv2d: {
        sweep:
          "outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/geometry-sweep_2026-11-18T08-51-46.json",
        sha256: "b9c253ebc734730800b6efb5fed85c650c2926f1aa665b20f7abfb32aaf623d5",
        date: "2026-11-18T08:51:56.313Z",
        candidateSet: "quick+",
        userAgent: [
          "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36",
        ],
        kernels: "82887096d13feac2",
        caseSet: "02186e45558e4151",
      },
      "i8a8-linear": {
        sweep:
          "outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/geometry-sweep_2026-11-18T08-51-46.json",
        sha256: "b9c253ebc734730800b6efb5fed85c650c2926f1aa665b20f7abfb32aaf623d5",
        date: "2026-11-18T08:51:56.313Z",
        candidateSet: "quick+",
        userAgent: [
          "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36",
        ],
        kernels: "834e8806e13400a9",
        caseSet: "3d32dc6f10559af2",
      },
      "i8a8-attention": {
        sweep:
          "outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/geometry-sweep_2026-11-18T08-51-46.json",
        sha256: "b9c253ebc734730800b6efb5fed85c650c2926f1aa665b20f7abfb32aaf623d5",
        date: "2026-11-18T08:51:56.313Z",
        candidateSet: "quick+",
        userAgent: [
          "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36",
        ],
        kernels: "b605a1cbd123789d",
        caseSet: "8ab1a86b13087640",
      },
      "i8a8-conv3d": {
        sweep:
          "outputs/workbench/browser-nvidia-geforce-rtx-5070-ti/geometry-sweep_2026-11-18T08-51-46.json",
        sha256: "b9c253ebc734730800b6efb5fed85c650c2926f1aa665b20f7abfb32aaf623d5",
        date: "2026-11-18T08:51:56.313Z",
        candidateSet: "quick+",
        userAgent: [
          "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36",
        ],
        kernels: "c91b3368411e71d9",
        caseSet: "27ce9da45b359b14",
      },
    },
  },
};
