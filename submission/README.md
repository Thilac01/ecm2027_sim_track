# ECM 2027 Chamber Service

**Simulation candidate · 23 December 2026 · No official score**

The image attempts the full maintenance sequence. The combined controller uses a recorded task reference and feedback from robot observations. It has no access to evaluator state, scoring signals or internet services. It is intended only for this simulation. Do not use it on a physical robot.

## Build the competition image from this repository

This folder contains the entire policy client, the model, the protocol bindings and the tests. The parent repository supplies the simulator. No training downloads are needed to build the client.

From the repository root in Windows PowerShell, start Docker Desktop in Linux container mode and run

```powershell
powershell.exe -NoProfile -File .\submission\Build-Policy.ps1
```

The script verifies the bundled model, builds for Linux AMD64, runs the offline checks, then exports a timestamped Docker image to `submission/dist/`. Use that image for simulator validation. Only the source and compiled model belong in Git. The image archive and raw demonstrations are ignored.

If local policy prevents scripts, run the following commands one at a time, continuing only after each succeeds.

```powershell
docker build --platform linux/amd64 --tag ecm27-policy:candidate .\submission
docker run --rm --network none --platform linux/amd64 ecm27-policy:candidate --self-test
docker image save --output .\submission\ecm27-policy.tar ecm27-policy:candidate
```

The remaining commands for local policy development use the `submission` folder as their working directory unless a different location is specified. The simulator launch commands use the full organizer checkout.

## Test a previously downloaded image on Windows

Start Docker Desktop in Linux container mode. Keep the downloaded image archive compressed. The following commands are optional and only apply to the original prebuilt archive. From PowerShell in the folder containing the image run

```powershell
docker load -i .\ECM2027_Policy.tar.gz
docker run --rm --network none --platform linux/amd64 ecm27-policy:candidate --self-test
```

Alternatively, from the extracted source folder, run `./Test-Policy.ps1 -Archive "$HOME\Downloads\ECM2027_Policy.tar.gz"`. The script also verifies the supplied image checksum. The offline test starts its own loopback service. No GPU or simulator is needed. A pass confirms the client can exchange messages and pass numerical checks.

## Run with the official simulator

Use the [organizer repository](https://github.com/rocochallenge/ecm2027_sim_track) and follow the evaluator installation instructions on a Linux NVIDIA host. Configure the scene path, device and number of environments. In the repository root start the service bound to loopback on that host.

```bash
./scripts/run_eval_env.sh --remote_protocol=grpc \
  --eval_env_config configs/evaluation/chamber_server.example.json \
  --ipc_host=127.0.0.1 --ipc_port=50000 \
  --eval_record_dir ./eval_result/episodes
```

In another terminal on the same Linux host, load the image and run

```bash
docker load -i ECM2027_Policy.tar.gz
docker run --rm --network host -e ECM27_EVAL_ENDPOINT=127.0.0.1:50000 ecm27-policy:candidate
```

For a managed evaluation, let the evaluator provide its private network and endpoint. The entrypoint takes no arguments and stays connected until stopped. Stop the client before shutting down a local server. The client exits on loss of an ambiguous Step response to avoid executing a command twice.

**Client allocation** — Linux AMD64, 2 vCPU and 2 GiB RAM suggested, zero GPUs and 0 MiB GPU memory. The simulator is external. The archive includes the compiled model, code, Python and runtime libraries. If an upload accepts only a plain tar, run `docker save -o ecm27-policy.tar ecm27-policy:candidate` after loading. The source ZIP is for the team.

## What the controller does

The unavailable full-episode V3 checkpoint is not used. The earlier opening checkpoint did not cover the task. A product-of-exponentials forward kinematics model fitted from ten public Galbot trajectories estimates the robot base transform using both observed wrist poses and relative joint angles. The controller aligns the base for 85 steps and tracks an additional 4,639 commands at 50 Hz. It corrects base motion and planar arm targets for deviations from the reference. Both wrist quaternions use xyzw ordering.

The policy sends the supported 20-value legacy commands. This preserves the demonstration's unsmoothed base timing. The four encoded wheel channels include feedback mixed from three body velocities. The policy normalizes rotations and checks the evaluator's numerical bounds. Each environment has an independent counter, camera samples and grasp retry state. State advances after an accepted step.

| Reference steps, zero based | Intended operation |
|---|---|
| 0–608 | Approach and push the hinged lid open |
| 609–889 | Grasp and lift the old disk, then transport it |
| 890–1127 | Release the disk in the box and approach the sponge |
| 1128–3290 | Grasp the sponge and attempt to wipe all five surfaces |
| 3291–3443 | Release the sponge and approach the replacement |
| 3444–4061 | Grasp, transport and install the replacement disk |
| 4062–4638 | Release the disk and close the lid |

The green sponge estimate uses the head image at the aligned start. A weak detection falls back to the nominal location. A near-empty gripper closure triggers at most two short pickup retries. The arm path returns to the reference after pickup. Once the trajectory ends, the policy holds the final target with base feedback until the simulator resets the slot.

**Main risks** — The sequence advances on a timer. There is no independent success detector for lid opening, disk transport, wiping contact or installation. A failed early grasp can prevent later points. The approximate camera calibration and sponge orientation are unverified. The controller does not explicitly correct for sponge yaw. Base recovery, gripper contacts and collisions require physics validation.

## Pre-submission checks

1. Confirm repeated resets, both loaded and empty gripper positions, base tracking and all camera observations in an actual run.
2. Review the recorded episode video and milestone log for lid lift and stabilization, old disk pickup and packing, sponge pickup, each of the five wipes, replacement pickup and seating, and stable closure.
3. Run multiple randomized starts and compare all 20 episode results. The [official rules](https://nrp.gov.sg/SGEAIchallenge/challenge/) award up to 13 points per episode. The percentage is 100 times total points divided by 260. A clean interface test gives no evidence of competition points.
4. Check the latest organizer instructions before upload. The published deadline is 30 December 2026 at noon Singapore time, 9.30 am Sri Lanka time. The latest valid entry counts, with up to five valid submissions per team.

## Rebuild from the included model

```bash
docker build --platform linux/amd64 -t ecm27-policy:local .
docker run --rm --network none ecm27-policy:local --self-test
docker save -o ecm27-local.tar ecm27-policy:local
```

The source build requires internet for the pinned base image and Python packages. The image runs offline. The supplied archive was assembled from the official Python base layers and pinned wheels using OCI and Skopeo. Rebuilding with Docker can change the image digest.

## Reproduce the fit and offline test

Use Python 3.12 in a fresh environment in the extracted source folder. These optional steps require about 1 GB of available disk space and download eleven public archives. The checked-in model is ready for use without them.

```bash
python -m pip install -r app/requirements.txt scipy==1.17.0 h5py==3.16.0
python get_data.py
python fit.py
python compile_policy.py
python verify.py
python app/client.py --self-test
```

The [public training data](https://huggingface.co/datasets/sgeaichallenge/ecm2027_sim_data) are listed in episodes.json with SHA-256 digests. The loader extracts only galbot_success.hdf5. The fit uses the first ten files. The eleventh, ChamberServiceTask_1792819967126470, is held out for the kinematics check and provides the reference commands. It is therefore not an independent test of task success. The compiler writes app/model.npz. The deployed client does not load demonstration files.

To exercise the entire local transport path, run `python mock_trace.py` followed by `ECM27_EVAL_ENDPOINT=127.0.0.1:50173 python app/client.py` in a second Linux shell. This mock sends recorded proprioception and blank camera frames independently of the returned commands. Its PASS line marks completion. The mock then closes the channel, so a final UNAVAILABLE error on the client is expected. This exercise cannot measure the effect of any command on the robot.

The [official protocol](https://github.com/rocochallenge/ecm2027_sim_track/blob/main/robofinals/distributed/policy_v1.proto) and license are included in app. Python bindings were generated with grpcio-tools 1.86.1.
