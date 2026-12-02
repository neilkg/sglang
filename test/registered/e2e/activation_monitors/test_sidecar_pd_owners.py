"""Prefill and decode worker selection is independent of the scorer owner."""

import json
import subprocess
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

import requests
import test_sidecar as _sidecar
from sglang_activation_monitor_sidecar.routing import _owner_id

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    CustomTestCase,
    find_available_port,
    popen_launch_pd_server,
    terminate_and_kill_process_tree,
)
from sglang.utils import wait_for_http_ready

register_cuda_ci(est_time=240, stage="extra-b", runner_config="4-gpu-h100")


class TestSidecarPDOwners(_sidecar.SidecarFixture, CustomTestCase):
    @classmethod
    def start_owner_scorers(cls):
        endpoint = cls.engine_options.pop("activation_monitor_sidecar_endpoint")
        feature2 = f"tcp://127.0.0.1:{find_available_port(21000)}"
        port2 = find_available_port(31000)
        cls.scorers = [cls.url, f"http://127.0.0.1:{port2}"]
        command = list(cls.sidecar_command)
        command[command.index("--feature-endpoint") + 1] = feature2
        command[command.index("--port") + 1] = str(port2)
        process = subprocess.Popen(command)
        cls.addClassCleanup(terminate_and_kill_process_tree, process)
        wait_for_http_ready(cls.scorers[1] + "/health", timeout=60, process=process)
        addresses = [urlsplit(url) for url in cls.scorers]
        cls.owners = [_owner_id(addr.hostname, addr.port) for addr in addresses]
        cls.routing_key = uuid.uuid4().hex
        cls.api_key = uuid.uuid4().hex
        cls.engine_options["activation_monitor_sidecar_default_owner"] = addresses[
            0
        ].netloc
        cls.engine_options["activation_monitor_sidecar_owners"] = {
            addresses[0].netloc: endpoint,
            addresses[1].netloc: feature2,
        }

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.start_owner_scorers()
        options = dict(
            cls.engine_options,
            # Allow four simultaneous admissions with the default PD reservation.
            max_total_tokens=4096,
            activation_monitor_sidecar_input_scores=True,
            disaggregation_transfer_backend="mooncake",
        )
        model = options.pop("model_path")
        args = []
        for key, value in options.items():
            args.append("--" + key.replace("_", "-"))
            if value is not True:
                args.append(
                    json.dumps(value) if isinstance(value, (dict, list)) else str(value)
                )
        cls.servers = []
        for gpu, role in enumerate(("prefill", "prefill", "decode")):
            url = f"http://127.0.0.1:{find_available_port(40000 + gpu * 1000)}"
            bootstrap = find_available_port(47000 + gpu * 1000)
            process = popen_launch_pd_server(
                model,
                url,
                timeout=180,
                api_key=cls.api_key,
                env={"SGLANG_SCORER_ROUTING_KEY": cls.routing_key},
                other_args=[
                    *args,
                    "--base-gpu-id",
                    str(gpu),
                    "--disaggregation-mode",
                    role,
                    "--disaggregation-bootstrap-port",
                    str(bootstrap),
                    "--nccl-port",
                    str(find_available_port(52000 + gpu * 1000)),
                ],
            )
            cls.addClassCleanup(terminate_and_kill_process_tree, process)
            cls.servers.append((url, bootstrap, process))
        for url, _, process in cls.servers:
            wait_for_http_ready(url + "/health", timeout=240, process=process)

    def generate(self, prefill, owner, tokens, length):
        url, bootstrap, _ = self.servers[prefill]
        rid = uuid.uuid4().hex
        body = dict(
            input_ids=tokens,
            rid=rid,
            scorer_owner=self.owners[owner],
            bootstrap_host="127.0.0.1",
            bootstrap_port=bootstrap,
            bootstrap_room=uuid.uuid4().int % (1 << 50),
            sampling_params=dict(temperature=0, max_new_tokens=length, ignore_eos=True),
        )

        def post(server):
            response = requests.post(
                server + "/generate",
                json=body,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "X-SGLang-Scorer-Authorization": f"Bearer {self.routing_key}",
                },
                timeout=120,
            )
            response.raise_for_status()
            return response.json()

        with ThreadPoolExecutor(2) as pool:
            pre, dec = pool.map(post, (url, self.servers[2][0]))
        self.assertEqual(len(dec["output_ids"]), length)
        self.assertEqual(pre["output_ids"][0], dec["output_ids"][0])
        output = self.snapshot(rid, url=self.scorers[owner])
        inputs = self.snapshot(rid, url=self.scorers[owner], scope="input")
        self.check_scores(output, length)
        self.check_scores(inputs, len(tokens))
        for name, monitor in inputs["monitors"].items():
            self.assertEqual(
                monitor["scores"][-1], output["monitors"][name]["scores"][0]
            )
        self.assertEqual(
            requests.get(
                f"{self.scorers[1 - owner]}/v1/monitor_scores/{rid}", timeout=5
            ).status_code,
            404,
        )
        return pre["meta_info"]["cached_tokens"], inputs["monitors"]

    def test_owner_isolation_and_same_owner_branch(self):
        prompt = list(range(1, 81))
        # Identical tokens on the same prefill must miss across owners.
        for owner in (0, 1):
            cached, inputs = self.generate(0, owner, prompt, 12)
            self.assertEqual(cached, 0)
            cached, branch = self.generate(0, owner, prompt[:64] + [90], 1)
            self.assertGreater(cached, 0)
            for name in inputs:
                self.assertEqual(
                    inputs[name]["scores"][:cached], branch[name]["scores"][:cached]
                )
        # Both prefills serve both owners, converging on a single decode.
        with ThreadPoolExecutor(4) as pool:
            runs = [
                pool.submit(
                    self.generate, p, owner, prompt + [100 + p, 110 + owner], 128
                )
                for p in (0, 1)
                for owner in (0, 1)
            ]
            for run in runs:
                run.result()


if __name__ == "__main__":
    unittest.main()
