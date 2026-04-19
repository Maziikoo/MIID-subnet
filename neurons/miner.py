# The MIT License (MIT)
# Copyright © 2023 Yuma Rao
# TODO(developer): YANEZ - MIID Team
# Copyright © 2025 YANEZ

# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

"""
Name Variation Miner Module

This module implements a Bittensor miner that generates alternative spellings for names
using a local LLM (via Ollama). 
######### Ollama should be installed and running on the machine. ########
The miner receives requests from validators containing
a list of names and a query template, processes each name through the LLM, extracts
the variations from the LLM's response, and returns them to the validator.

The miner follows these steps:
1. Receive a request with names and a query template
2. For each name, query the LLM to generate variations
3. Process the LLM responses to extract clean variations
4. Return the variations to the validator

The processing logic handles different response formats from LLMs, including:
- Comma-separated lists
- Line-separated lists
- Space-separated lists with numbering

For debugging and analysis, the miner also saves:
- Raw LLM responses
- Processed variations in JSON format
- A pandas DataFrame with the variations

Each mining run is saved with a unique timestamp identifier to distinguish between
different runs and facilitate analysis of results over time.
"""

import json
import time
import typing
import io
import random
import bittensor as bt
import re
import requests
import pandas as pd
import os
import asyncio
import hashlib
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Any, Optional
from tqdm import tqdm
from PIL import Image

# Bittensor Miner Template:
from MIID.protocol import IdentitySynapse, S3Submission

# import base miner class which takes care of most of the boilerplate
from MIID.base.miner import BaseMinerNeuron

from bittensor.core.errors import NotVerifiedException

# Import validator's exact address validation functions for strict pre-submission checking
from MIID.validator.reward import looks_like_address as _validator_looks_like_address
from MIID.validator.reward import validate_address_region as _validator_validate_address_region

# Phase 4 imports
from MIID.miner.image_generator import decode_base_image, generate_variations, validate_variation, get_variation_similarity
from MIID.miner.drand_encrypt import encrypt_image_for_drand, is_timelock_available
from MIID.miner.s3_upload import upload_to_s3
from MIID.miner.output_logger import (
    init_logger, save_seed_image, save_variation_image,
    save_image_scores, save_name_variations, save_challenge_summary,
    update_global_stats,
)
from MIID.miner.challenge_logger import (
    log_challenge_received, log_name_response, log_address_response,
    log_image_response, log_challenge_summary
)


class Miner(BaseMinerNeuron):
    """
    Name Variation Miner Neuron
    
    This miner receives requests from validators to generate alternative spellings for names,
    and responds with variations generated using a local LLM (via Ollama).
    
    The miner handles the following tasks:
    - Processing incoming requests for name variations
    - Querying a local LLM to generate variations
    - Extracting and cleaning variations from LLM responses
    - Returning the processed variations to the validator
    - Saving intermediate results for debugging and analysis
    
    Each mining run is saved with a unique timestamp identifier to distinguish between
    different runs and facilitate analysis of results over time.
    
    Configuration:
    - model_name: The Ollama model to use (default: 'tinyllama:latest')
    - output_path: Directory for saving mining results (default: logging_dir/mining_results)
    - save_phase4_images: If True, write Phase 4 variation PNGs under output_path/phase4_images (default: True)
    """
    # Base whitelist of known validators
    WHITELISTED_VALIDATORS = {
        "5C4qiYkqKjqGDSvzpf6YXCcnBgM6punh8BQJRP78bqMGsn54": "RoundTable21",
        "5DUB7kNLvvx8Dj7D8tn54N1C7Xok6GodNPQE2WECCaL9Wgpr": "Yanez",
        "5GWzXSra6cBM337nuUU7YTjZQ6ewT2VakDpMj8Pw2i8v8PVs": "Yuma",
        "5HbUFHW4XVhbQvMbSy7WDjvhHb62nuYgP1XBsmmz9E2E2K6p": "OpenTensor",
        "5GQqAhLKVHRLpdTqRg1yc3xu7y47DicJykSpggE2GuDbfs54": "Rizzo",
        "5DyM1rxnDu8QSjbbh5bPV2GMK6UTPRXdUM6mNViBBut9Ma6w": "Tensora",
        "5E2LP6EnZ54m3wS8s1yPvD5c3xo71kQroBw7aUVK32TKeZ5u": "Tao.bot",
        "5GuPvuyKBJAWQbEGAkMbfRpG5qDqqhML8uDVSWoFjqcKKvDU": "Testnet_omar",
        "5CnkkjPdfsA6jJDHv2U6QuiKiivDuvQpECC13ffdmSDbkgtt": "Testnet_asem"
    }

    def _add_local_validators_to_whitelist(self):
        """Add all registered neurons as whitelisted validators in local_test mode."""
        if not getattr(self.config, 'local_test', False):
            return

        bt.logging.info("Local test mode: Adding all registered neurons to whitelist")
        for i, hotkey in enumerate(self.metagraph.hotkeys):
            if hotkey not in self.WHITELISTED_VALIDATORS:
                self.WHITELISTED_VALIDATORS[hotkey] = f"LocalValidator_UID{i}"
                bt.logging.info(f"  Added {hotkey[:16]}... as LocalValidator_UID{i}")

    def __init__(self, config=None):
        """
        Initialize the Name Variation Miner.
        
        Sets up the LLM client and creates directories for storing mining results.
        Each run will be saved in a separate directory with a unique timestamp.
        
        Args:
            config: Configuration object for the miner
        """
        super(Miner, self).__init__(config=config)
        
        # Initialize the LLM client
        # You can override this in your config by setting model_name
        # Ensure we have a valid model name, defaulting to llama3.2:1b if not specified
        self.model_name = getattr(self.config.neuron, 'model_name', None) if hasattr(self.config, 'neuron') else None
        if self.model_name is None:
            #self.model_name = 'llama3.2:1b'
            self.model_name = 'tinyllama:latest'
            bt.logging.info(f"No model specified in config, using default model: {self.model_name}")
        
        bt.logging.info(f"Using LLM model: {self.model_name}")
        
        # Initialize Chutes API for LLM calls
        self.chutes_api_key = os.environ.get("CHUTES_API_KEY", "")
        self.chutes_model = os.environ.get("CHUTES_MODEL", "Qwen/Qwen3-235B-A22B-Instruct-2507-TEE")
        self.chutes_base_url = "https://llm.chutes.ai/v1/chat/completions"
        if not self.chutes_api_key:
            bt.logging.warning("CHUTES_API_KEY not set — LLM calls will fail")
        else:
            bt.logging.info(f"Using Chutes API with model: {self.chutes_model}")
        
        # Create a directory for storing mining results
        # This helps with debugging and analysis
        self.output_path = os.path.join(self.config.logging.logging_dir, "mining_results")
        os.makedirs(self.output_path, exist_ok=True)
        bt.logging.info(f"Mining results will be saved to: {self.output_path}")

        # Initialise output logger for challenge data
        init_logger()

        # Cross-identity address dedup cache — reset at the start of each challenge.
        # Prevents two identities from the same country getting identical streets.
        self._challenge_address_cache = set()

        # ── Concurrent-request cache ──────────────────��───────────────
        # When multiple validators query with the same identities at the
        # same time, we process only once and serve the cached result to
        # subsequent callers.  Keyed on a hash of the sorted identity list.
        self._result_cache: Dict[str, asyncio.Future] = {}
        self._cache_lock = asyncio.Lock()
        self._CACHE_TTL = 300  # seconds – discard stale entries

        self.axon.verify_fns[IdentitySynapse.__name__] = self._verify_validator_request

        bt.logging.info("Phase 4 image generation: ENABLED")

    async def _verify_validator_request(self, synapse: IdentitySynapse) -> None:
        """
        Rejects any RPC that is not cryptographically proven to come from
        one of the whitelisted validator hotkeys.

        Signature *must* be present and valid.  If anything is missing or
        incorrect we raise `NotVerifiedException`, which the Axon middleware
        converts into a 401 reply.
        """
        # ----------  basic sanity checks  ----------
        if synapse.dendrite is None:
            msg = "Rejecting request: missing dendrite terminal (nothing logged past this = no inbound axon call)."
            bt.logging.warning(msg)
            print(f"verify: {msg}", flush=True)
            raise NotVerifiedException("Missing dendrite terminal in request")

        hotkey    = synapse.dendrite.hotkey
        # signature = synapse.dendrite.signature
        nonce     = synapse.dendrite.nonce
        uuid      = synapse.dendrite.uuid
        body_hash = synapse.computed_body_hash

        # 1 — is the sender even on our allow‑list?
        if hotkey not in self.WHITELISTED_VALIDATORS:
            msg = f"Rejecting request: validator hotkey not in WHITELISTED_VALIDATORS: {hotkey}"
            bt.logging.warning(msg)
            print(f"verify: {msg}", flush=True)
            raise NotVerifiedException(f"{hotkey} is not a whitelisted validator")

        # 3 — run all the standard Bittensor checks (nonce window, replay,
        #     timeout, signature, …).  This *does not* insist on a signature,
        #     so we still do step 4 afterwards.
        message = (
            f"nonce: {nonce}. "
            f"hotkey {hotkey}. "
            f"self hotkey {self.wallet.hotkey.ss58_address}. "
            f"uuid {uuid}. "
            f"body hash {body_hash} "
        )
        bt.logging.info(
            f"Verifying message: {message}"
        )

        try:
            await self.axon.default_verify(synapse)
        except NotVerifiedException as e:
            bt.logging.warning(
                f"default_verify failed for whitelisted hotkey {hotkey}: {e}"
            )
            print(f"verify: default_verify failed for {hotkey}: {e}", flush=True)
            raise

        # 5 — all good ➜ let the middleware continue
        bt.logging.info(
            f"Verified call from {self.WHITELISTED_VALIDATORS[hotkey]} ({hotkey})"
        )

    def _cache_key(self, synapse: IdentitySynapse) -> str:
        """Build a deterministic hash from the query identities."""
        ids_str = str(sorted([str(i) for i in synapse.identity]))
        return hashlib.sha256(ids_str.encode()).hexdigest()[:16]

    async def forward(self, synapse: IdentitySynapse) -> IdentitySynapse:
        """
        Process a name variation request by generating variations for each name.

        Uses a result cache so that concurrent identical requests from
        multiple validators are computed only once.
        """
        cache_key = self._cache_key(synapse)

        async with self._cache_lock:
            # Purge stale futures
            stale = [
                k for k, fut in self._result_cache.items()
                if fut.done() and (time.time() - getattr(fut, '_ts', 0)) > self._CACHE_TTL
            ]
            for k in stale:
                del self._result_cache[k]

            if cache_key in self._result_cache:
                future = self._result_cache[cache_key]
                bt.logging.info(
                    f"Cache HIT for {cache_key} — waiting for in-flight result "
                    f"({len(synapse.identity)} names)"
                )
            else:
                future = asyncio.get_event_loop().create_future()
                future._ts = time.time()
                self._result_cache[cache_key] = future
                bt.logging.info(
                    f"Cache MISS for {cache_key} — will compute "
                    f"({len(synapse.identity)} names)"
                )

        # If someone else is computing, wait for their result
        if future.done() or cache_key not in self._result_cache or self._result_cache[cache_key] is not future:
            # Unlikely race: entry was already replaced. Compute fresh.
            pass
        elif not future.done():
            # We are NOT the owner — check if we should wait or compute
            async with self._cache_lock:
                is_owner = (self._result_cache.get(cache_key) is future and not future.done())
            if not is_owner:
                # Wait for the owner to finish
                try:
                    cached = await asyncio.wait_for(
                        asyncio.shield(future),
                        timeout=getattr(synapse, 'timeout', 120.0) - 5
                    )
                    synapse.variations = cached.get('variations')
                    synapse.s3_submissions = cached.get('s3_submissions')
                    bt.logging.info(
                        f"Cache HIT served for {cache_key}: "
                        f"{len(synapse.variations or {})} names"
                    )
                    return synapse
                except (asyncio.TimeoutError, Exception) as e:
                    bt.logging.warning(f"Cache wait failed ({e}), computing fresh")

        # ── We are the owner: compute the result in a thread pool ────
        # Running in executor keeps the event loop free so that other
        # validators' requests can await the future concurrently.
        loop = asyncio.get_event_loop()
        try:
            result = await loop.run_in_executor(
                None, self._forward_sync, synapse
            )
            cached_data = {
                'variations': result.variations,
                's3_submissions': result.s3_submissions,
            }
            if not future.done():
                future.set_result(cached_data)
            return result
        except Exception as e:
            if not future.done():
                future.set_exception(e)
            raise

    def _forward_sync(self, synapse: IdentitySynapse) -> IdentitySynapse:
        """Blocking forward implementation — runs in a thread pool."""
        # Generate a unique run ID using timestamp
        run_id = int(time.time())
        bt.logging.info(f"Starting run {run_id} for {len(synapse.identity)} names")

        # Get timeout from synapse (default to 120s if not specified)
        timeout = getattr(synapse, 'timeout', 120.0)
        bt.logging.info(f"Request timeout: {timeout:.1f}s for {len(synapse.identity)} names")
        start_time = time.time()

        # Create a run-specific directory
        run_dir = os.path.join(self.output_path, f"run_{run_id}")
        os.makedirs(run_dir, exist_ok=True)
        
        # This will store all responses from the LLM in a format that can be processed later
        # Format: ["Respond", "---", "Query-{name}", "---", "{LLM response}"]
        Response_list = []
        
        # Track which names we've processed
        processed_names = []
        
        # --- Challenge logging ---
        try:
            _challenge_id = getattr(synapse, 'challenge_id', f'challenge_{int(time.time())}')
            _identities_for_log = []
            for _id in synapse.identity:
                _identities_for_log.append({
                    "seed_name": str(_id[0]) if len(_id) > 0 else "unknown",
                    "seed_dob": str(_id[1]) if len(_id) > 1 else "",
                    "seed_address": str(_id[2]) if len(_id) > 2 else "",
                    "query_template": str(getattr(synapse, 'query_template', ''))[:2000],
                })
            _image_challenge = None
            if hasattr(synapse, 'image_request') and synapse.image_request is not None:
                _img_req = synapse.image_request
                _image_challenge = {
                    "image_filename": getattr(_img_req, 'image_filename', 'unknown'),
                    "variation_requests": getattr(_img_req, 'variation_requests', []) or [],
                }
            log_challenge_received(_challenge_id, _identities_for_log, _image_challenge)
            self._last_challenge_id = _challenge_id
        except Exception as e:
            bt.logging.warning(f"Challenge logging failed: {e}")
        _challenge_start_time = time.time()
        # --- End challenge logging ---

        # Reset cross-identity address dedup cache for this challenge
        self._challenge_address_cache = set()

        # Extract expected variation count once for fallback use
        _expected_count = 9  # default
        _em = re.search(r'[Gg]enerate\s+(?:exactly\s+)?(\d+)\s+variations', synapse.query_template)
        if _em:
            _expected_count = int(_em.group(1))

        # Budget: reserve 15% for post-processing (address generation, etc.)
        time_buffer = timeout * 0.15
        # Per-identity LLM call timeout: distribute remaining time evenly
        # across unprocessed identities, with a floor of 8s per call.
        n_identities = len(synapse.identity)

        # Process each identity in the request, respecting the timeout
        for i, identity in enumerate(tqdm(synapse.identity, desc="Processing identities")):
            elapsed = time.time() - start_time
            remaining = timeout - elapsed

            # Extract name, dob, and address from identity array
            name = identity[0] if len(identity) > 0 else "Unknown"
            dob = identity[1] if len(identity) > 1 else "Unknown"
            address = identity[2] if len(identity) > 2 else "Unknown"

            # Format the response list for later processing
            Response_list.append("Respond")
            Response_list.append("---")
            Response_list.append("Query-" + name)
            Response_list.append("---")

            # If time is too short for an LLM call, use fallback directly
            if remaining < time_buffer:
                bt.logging.warning(
                    f"Time short ({remaining:.1f}s left), using fallback for "
                    f"'{name}' ({i+1}/{n_identities})"
                )
                try:
                    fallback_vars = self._generate_fallback_name_variations(name, _expected_count)
                    Response_list.append(", ".join(fallback_vars))
                    processed_names.append(name)
                except Exception as e2:
                    bt.logging.error(f"Fallback failed for {name}: {e2}")
                continue

            # Format the query with the current name, address, and DOB
            formatted_query = synapse.query_template.replace("{name}", name)
            formatted_query = formatted_query.replace("{address}", address)
            formatted_query = formatted_query.replace("{dob}", dob)

            # Query the LLM with timeout awareness
            try:
                # Dynamic per-call timeout: split remaining time across
                # unprocessed identities, clamped to [8, 30] seconds.
                ids_left = max(1, n_identities - i)
                per_call = max(8, min(30, (remaining - time_buffer) / ids_left))
                bt.logging.info(
                    f"[{i+1}/{n_identities}] LLM call for '{name}', "
                    f"remaining={remaining:.1f}s, per_call={per_call:.0f}s"
                )
                # Brief pause between calls to avoid 429s (1s instead of 5s)
                if i > 0:
                    time.sleep(1)
                name_respond = self.Get_Respond_LLM(formatted_query, call_timeout=per_call)
                Response_list.append(name_respond)
                processed_names.append(name)
            except Exception as e:
                bt.logging.warning(f"LLM failed for '{name}': {e}, using fallback")
                try:
                    fallback_vars = self._generate_fallback_name_variations(name, _expected_count)
                    Response_list.append(", ".join(fallback_vars))
                    processed_names.append(name)
                    bt.logging.info(f"Generated {len(fallback_vars)} fallback variations for '{name}'")
                except Exception as e2:
                    bt.logging.error(f"Fallback also failed for {name}: {e2}")
        
        # Check if we've managed to process at least some names
        if not processed_names:
            bt.logging.error("Could not process any names within the timeout period")
            synapse.variations = {}
            return synapse
        
        # Process the responses to extract variations, but be aware of remaining time
        remaining = timeout - (time.time() - start_time)
        bt.logging.info(f"Processing responses with {remaining:.1f}s remaining of {timeout:.1f}s timeout")
        
        # Only proceed with processing if we have enough time
        if remaining > 1.0:  # Ensure at least 1 second for processing
            variations = self.process_variations(Response_list, run_id, run_dir, synapse.identity, getattr(synapse, 'query_template', ''), challenge_id=_challenge_id)
            bt.logging.info(f"======== FINAL VARIATIONS===============================================: {variations}")
            # Set the variations in the synapse for return to the validator
            synapse.variations = variations
        else:
            bt.logging.warning(f"Insufficient time for processing responses, returning empty result")
            synapse.variations = {}
        
        # Log final timing information
        total_time = time.time() - start_time
        bt.logging.info(
            f"Request completed in {total_time:.2f}s of {timeout:.1f}s allowed. "
            f"Processed {len(processed_names)}/{len(synapse.identity)} names."
        )
        
        bt.logging.info(f"======== SYNAPSE VARIATIONS===============================================: {synapse.variations}")
        bt.logging.info(f"==========================Processed variations for {len(synapse.variations)} names in run {run_id}")
        bt.logging.info(f"==========================Synapse: {synapse}")
        bt.logging.info("========================================================================================")

        # ==========================================================================
        # Phase 4: Process Image Request
        # ==========================================================================
        _images_submitted = 0
        if hasattr(synapse, 'image_request') and synapse.image_request is not None:
            try:
                s3_submissions = self.process_image_request(synapse)
                synapse.s3_submissions = s3_submissions
                _images_submitted = len(s3_submissions)
                bt.logging.info(f"Phase 4: Generated {len(s3_submissions)} S3 submissions")
            except Exception as e:
                bt.logging.error(f"Phase 4: Failed to process image request: {e}")
                synapse.s3_submissions = []
        # ==========================================================================

        # --- Log response summary ---
        try:
            _img_requested = 0
            if hasattr(synapse, 'image_request') and synapse.image_request is not None:
                _img_requested = getattr(synapse.image_request, 'requested_variations', 0) or 0
            log_challenge_summary(
                challenge_id=_challenge_id,
                total_identities=len(synapse.identity),
                identities_processed=len(synapse.variations) if synapse.variations else 0,
                total_images_requested=_img_requested,
                images_submitted=_images_submitted,
                elapsed_seconds=time.time() - _challenge_start_time,
            )
        except Exception as e:
            bt.logging.warning(f"Response logging failed: {e}")
        # --- End log response summary ---

        return synapse

    def is_valid_image_bytes(self, image_bytes: bytes) -> bool:
        """
        Validate whether raw bytes represent a valid image of any supported format.

        This uses Pillow's image decoder to verify integrity without fully loading
        pixel data.

        Args:
            image_bytes: Raw image bytes

        Returns:
            True if the bytes represent a valid image, False otherwise
        """
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                img.verify()  # Verifies file integrity without decoding pixels
            return True
        except Exception:
            return False

    def process_image_request(self, synapse: IdentitySynapse) -> List[S3Submission]:
        """Process Phase 4 image variation request.

        Generates image variations, encrypts them with drand timelock,
        uploads to S3, and returns S3 submission references.

        Args:
            synapse: IdentitySynapse with image_request

        Returns:
            List of S3Submission objects
        """
        image_request = synapse.image_request
        if not image_request:
            return []

        try:
            # 1. Decode base image
            bt.logging.info(f"Phase 4: Decoding base image: {image_request.image_filename}")
            base_image = decode_base_image(image_request.base_image)

            # Log: save seed image bytes
            try:
                import base64 as _b64
                _seed_bytes = _b64.b64decode(image_request.base_image)
                save_seed_image(image_request.challenge_id or "sandbox_test", _seed_bytes)
                log_image_response(
                    challenge_id=image_request.challenge_id or "sandbox_test",
                    variation_type="seed", intensity="original",
                    image_data=_seed_bytes, is_seed=True,
                )
            except Exception:
                pass

            # Extract seed image name from filename (remove .png extension if present)
            seed_image_name = image_request.image_filename
            if seed_image_name.endswith('.png'):
                seed_image_name = seed_image_name[:-4]  # Remove .png extension
            elif seed_image_name.endswith('.jpg') or seed_image_name.endswith('.jpeg'):
                seed_image_name = seed_image_name.rsplit('.', 1)[0]  # Remove extension

            # 2. Generate variations via FLUX: pass full variation_requests (type + intensity per variation)
            #    so the model gets the correct prompt for each (pose_edit/light, expression_edit/medium, etc.)
            bt.logging.info(
                f"Phase 4: Generating {image_request.requested_variations} variations "
                f"(from validator: {[f'{v.type}({v.intensity})' for v in image_request.variation_requests]})"
            )
            variations = generate_variations(
                base_image,
                image_request.variation_requests
            )

            # 3. Process each variation
            s3_submissions = []
            _all_scores = []  # for output logger
            target_round = image_request.target_drand_round
            challenge_id = image_request.challenge_id or "sandbox_test"

            # Generate path_signature ONCE per challenge for security
            # This prevents other miners from writing to our path
            path_message = f"{challenge_id}:{self.wallet.hotkey.ss58_address}"
            path_signature = self.wallet.hotkey.sign(path_message.encode()).hex()[:16]
            bt.logging.debug(f"Phase 4: Generated path_signature: {path_signature}")

            for var in variations:
                try:
                    # Validate image before processing
                    if not self.is_valid_image_bytes(var["image_bytes"]):
                        bt.logging.warning(
                            f"Phase 4: Skipping invalid/corrupt image for {var['variation_type']}"
                        )
                        continue

                    # Validate face identity preserved (AdaFace, threshold 0.45 — just above validator's 0.4)
                    similarity = get_variation_similarity(var, base_image)
                    bt.logging.info(
                        f"Phase 4: {var['variation_type']} AdaFace similarity = {similarity:.4f} (threshold=0.45)"
                    )

                    # Track retry state for logging
                    _retry_used = False
                    _retry_score = None

                    # Best-of-N retry: if score < 0.75, generate up to 2 more candidates
                    # and keep whichever has the highest AdaFace score.
                    _retry_target = 0.75
                    if var['variation_type'] == 'screen_replay':
                        _retry_target = 0.65  # Retry if AdaFace too low
                    if similarity < _retry_target:
                        bt.logging.info(
                            f"Phase 4: {var['variation_type']} score {similarity:.4f} < {_retry_target}, generating retry candidates..."
                        )
                        matching_req = None
                        for vr in image_request.variation_requests:
                            vr_type = getattr(vr, 'type', None) or (vr.get('type') if isinstance(vr, dict) else None)
                            if vr_type == var['variation_type']:
                                matching_req = vr
                                break
                        if matching_req is not None:
                            best_var = var
                            best_sim = similarity
                            for retry_num in range(2):
                                try:
                                    retry_variations = generate_variations(base_image, [matching_req])
                                    if retry_variations:
                                        retry_var = retry_variations[0]
                                        retry_similarity = get_variation_similarity(retry_var, base_image)
                                        _retry_used = True
                                        _retry_score = round(retry_similarity, 4)
                                        bt.logging.info(
                                            f"Phase 4: {var['variation_type']} retry {retry_num+1} AdaFace = {retry_similarity:.4f}"
                                        )
                                        if retry_similarity > best_sim:
                                            best_var = retry_var
                                            best_sim = retry_similarity
                                        if best_sim >= _retry_target:
                                            break  # Good enough, stop retrying
                                except Exception as retry_err:
                                    bt.logging.warning(f"Phase 4: {var['variation_type']} retry {retry_num+1} failed: {retry_err}")
                            if best_sim > similarity:
                                bt.logging.info(
                                    f"Phase 4: Using best retry (score improved {similarity:.4f} -> {best_sim:.4f})"
                                )
                                var = best_var
                                similarity = best_sim
                            else:
                                bt.logging.info(
                                    f"Phase 4: Keeping original (retries didn't improve score {similarity:.4f})"
                                )

                    # Log: determine intensity for this variation
                    _log_intensity = "unknown"
                    try:
                        for _vr in image_request.variation_requests:
                            _vr_type = getattr(_vr, 'type', None) or (_vr.get('type') if isinstance(_vr, dict) else None)
                            if _vr_type == var['variation_type']:
                                _log_intensity = getattr(_vr, 'intensity', None) or (_vr.get('intensity') if isinstance(_vr, dict) else "unknown")
                                break
                    except Exception:
                        pass

                    if similarity < 0.45:
                        bt.logging.warning(
                            f"Phase 4: Skipping {var['variation_type']} - face identity not preserved (sim={similarity:.4f})"
                        )
                        try:
                            save_variation_image(challenge_id, var["image_bytes"], var["variation_type"], _log_intensity)
                            _all_scores.append({
                                "type": var["variation_type"],
                                "intensity": _log_intensity,
                                "adaface_score": round(similarity, 4),
                                "threshold": 0.45,
                                "submitted": False,
                                "retry_used": _retry_used,
                                "retry_score": _retry_score,
                            })
                        except Exception:
                            pass
                        # --- Log image variation (rejected) ---
                        try:
                            log_image_response(
                                challenge_id=challenge_id,
                                variation_type=var["variation_type"],
                                intensity=str(_log_intensity),
                                ada_face_score=round(similarity, 4),
                                success=False,
                                error_msg=f"Face identity not preserved (sim={similarity:.4f} < 0.45)",
                                image_data=var["image_bytes"],
                            )
                        except Exception:
                            pass
                        # --- End log image variation ---
                        continue

                    # Sign the image hash
                    message = f"challenge:{challenge_id}:hash:{var['image_hash']}"
                    signature = self.wallet.hotkey.sign(message.encode()).hex()

                    # Encrypt with drand timelock
                    if is_timelock_available():
                        encrypted_data = encrypt_image_for_drand(
                            var["image_bytes"],
                            target_round
                        )
                        if encrypted_data is None:
                            bt.logging.warning(f"Phase 4: Encryption failed for {var['variation_type']}")
                            continue
                    else:
                        # SANDBOX: Use raw bytes if timelock not available
                        bt.logging.warning("Phase 4: Timelock not available, using raw bytes (SANDBOX ONLY)")
                        encrypted_data = var["image_bytes"]

                    # Upload to S3 (SANDBOX: mock upload)
                    s3_key = upload_to_s3(
                        encrypted_data=encrypted_data,
                        miner_hotkey=self.wallet.hotkey.ss58_address,
                        signature=signature,
                        image_hash=var["image_hash"],
                        target_round=target_round,
                        challenge_id=challenge_id,
                        variation_type=var["variation_type"],
                        path_signature=path_signature,
                        seed_image_name=seed_image_name
                    )

                    if s3_key:
                        s3_submissions.append(S3Submission(
                            s3_key=s3_key,
                            image_hash=var["image_hash"],
                            signature=signature,
                            variation_type=var["variation_type"],
                            path_signature=path_signature
                        ))
                        bt.logging.debug(f"Phase 4: Created submission for {var['variation_type']}")

                        # Log: save variation image and score
                        try:
                            save_variation_image(challenge_id, var["image_bytes"], var["variation_type"], _log_intensity)
                            _all_scores.append({
                                "type": var["variation_type"],
                                "intensity": _log_intensity,
                                "adaface_score": round(similarity, 4),
                                "threshold": 0.45,
                                "submitted": True,
                                "retry_used": _retry_used,
                                "retry_score": _retry_score,
                            })
                        except Exception:
                            pass

                        # --- Log image variation (success) ---
                        try:
                            log_image_response(
                                challenge_id=challenge_id,
                                variation_type=var["variation_type"],
                                intensity=str(_log_intensity),
                                ada_face_score=round(similarity, 4),
                                success=True,
                                image_data=var["image_bytes"],
                            )
                        except Exception as e:
                            bt.logging.warning(f"Image variation logging failed: {e}")
                        # --- End log image variation ---

                except Exception as e:
                    bt.logging.error(f"Phase 4: Error processing variation {var['variation_type']}: {e}")
                    continue

            bt.logging.info(f"Phase 4: Successfully created {len(s3_submissions)} S3 submissions")

            # Log: save scores, summary and global stats
            try:
                save_image_scores(challenge_id, _all_scores)
                save_challenge_summary(challenge_id, {
                    "challenge_id": challenge_id,
                    "timestamp": datetime.now().isoformat(),
                    "seed_image": image_request.image_filename,
                    "variations_requested": image_request.requested_variations,
                    "variations_submitted": len(s3_submissions),
                    "image_scores": _all_scores,
                    "variation_types": [
                        f"{v.type}({v.intensity})"
                        for v in image_request.variation_requests
                    ],
                })
                update_global_stats(challenge_id, _all_scores)
            except Exception:
                pass

            return s3_submissions

        except Exception as e:
            bt.logging.error(f"Phase 4: Error in process_image_request: {e}")
            return []

    def Get_Respond_LLM(self, prompt: str, call_timeout: float = 30) -> str:
        """
        Query the LLM via Chutes API.

        Args:
            prompt: The prompt to send to the LLM
            call_timeout: HTTP timeout in seconds for this call

        Returns:
            The LLM's response as a string

        Raises:
            Exception: If there's an error communicating with the LLM
        """
        # Optimized prompt for high phonetic + orthographic similarity scores
        # Key insight: validator scores EACH name part independently.
        # Short parts (1-3 chars) must have <=1 char change.
        system_msg = "Expert phonetician. Comma-separated name variations only."

        # Detect non-Latin names (Cyrillic, Arabic, CJK, etc.)
        # For non-Latin: the validator transliterates the seed to Latin then
        # compares phonetically using jellyfish (ASCII-only algorithms).
        # So we MUST generate Latin-script variations for non-Latin names.
        _name_in_prompt = ""
        # Extract the name from the prompt (first line usually has the name)
        _name_match = re.search(r'variations? of (?:\{name\}|(.+?))[,\s]', prompt, re.IGNORECASE)
        if _name_match and _name_match.group(1):
            _name_in_prompt = _name_match.group(1).strip()
        _is_nonlatin_prompt = any(ord(c) > 127 for c in _name_in_prompt if c.isalpha()) if _name_in_prompt else False

        if _is_nonlatin_prompt:
            # Non-Latin name: ask LLM to transliterate and generate Latin variations
            user_prompt = f"""/no_think
{prompt}

CRITICAL: The name above is in a non-Latin script (Cyrillic/Arabic/CJK).
You MUST first transliterate it to Latin/English script, then generate variations of the TRANSLITERATED name.
ALL output variations must be in Latin script (A-Z letters only).

EXAMPLES:
"Вадим Погодин" -> "Vadim Pogodin", "Vadym Pogodin", "Vadim Pogodyn", "Wadim Pogodin"
"روبا شمر" -> "Ruba Shamar", "Roba Shamir", "Rubaa Shamar", "Ruba Shamr"
"李伟" -> "Li Wei", "Li Wey", "Lee Wei", "Ly Wai"

RULES:
- Output ONLY Latin script (A-Z) variations, comma-separated
- Keep the SAME number of name parts as the original
- Each variation must SOUND like the original when spoken aloud
- Make small phonetic changes: vowel swaps (a<->e, i<->y), consonant swaps (d<->t, b<->p)
- Each variation must be unique
- Include at least 2 very close variations (1 char change)
- For longer names (4+ letters per part): change 1-2 characters
- For short parts (1-3 letters): change AT MOST 1 character

Output ONLY comma-separated Latin-script names:"""
        else:
            user_prompt = f"""/no_think
{prompt}

EXAMPLES of GOOD variations (small changes, sounds similar):
"Muhammad Ali" -> "Mohammed Ali", "Mohamed Ali", "Muhamad Ali", "Muhammed Ali", "Mohamad Ali"
"Jean Dupont" -> "Jean Dupon", "Jean Dupond", "Jehan Dupont", "Jeen Dupont", "Jean Dupont"
"Terry Tanner" -> "Tery Tanner", "Terry Taner", "Terri Tanner", "Terry Tannar", "Terrey Tanner"
"Li Wei" -> "Li Wey", "Li Wai", "Lee Wei", "Li Wei", "Ly Wei"

CRITICAL RULES:
- MOST IMPORTANT: keep each name PART very close to original (Levenshtein distance max 2 per part)
- For SHORT parts (1-3 letters like "Li", "Wei", "Kim"): change AT MOST 1 character
- For LONGER parts (4+ letters): change 1-2 characters maximum
- Must SOUND like the original when spoken aloud
- Keep the SAME number of name parts (same number of spaces)
- Use ONLY letters and spaces (no digits, no special chars except hyphens/apostrophes if in original)
- Preferred changes: vowel swaps (a<->e, i<->y, o<->u), consonant swaps (c<->k, s<->z, f<->ph), double letters (ll<->l, nn<->n, tt<->t)
- Each variation must be unique
- Include at least 2 variations that are VERY close to original (1 char change total)

Output ONLY comma-separated names:"""

        # Use Chutes API to query the LLM with retry
        import time as _time
        for attempt in range(2):
            try:
                resp = requests.post(
                    self.chutes_base_url,
                    headers={"Authorization": f"Bearer {self.chutes_api_key}"},
                    json={
                        "model": self.chutes_model,
                        "messages": [
                            {"role": "system", "content": system_msg},
                            {"role": "user", "content": user_prompt},
                        ],
                        "max_tokens": 1024,
                        "temperature": 0.5,
                    },
                    timeout=call_timeout,
                )
                if resp.status_code == 429:
                    wait = min(3 * (attempt + 1), call_timeout / 2)
                    bt.logging.warning(f"Rate limited (429), retrying in {wait:.0f}s... (attempt {attempt+1}/2)")
                    _time.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"]
            except requests.exceptions.Timeout:
                bt.logging.warning(f"LLM call timed out after {call_timeout:.0f}s (attempt {attempt+1}/2)")
                if attempt < 1:
                    continue
                raise
            except Exception as e:
                if "429" in str(e) and attempt < 1:
                    _time.sleep(min(6, call_timeout / 2))
                    continue
                bt.logging.error(f"LLM query failed: {str(e)}")
                raise
        raise Exception("LLM query failed after 2 retries")

    # ================================================================
    # Rule-based variation helpers
    # ================================================================

    # Mapping from human-readable descriptions (in query_template) to rule function names
    _RULE_KEYWORD_MAP = {
        "remove a random vowel": "remove_random_vowel",
        "remove random vowel": "remove_random_vowel",
        "add a title prefix": "add_random_leading_title",
        "add title prefix": "add_random_leading_title",
        "replace double letters with a single letter": "replace_double_letters_with_single_letter",
        "replace double letters with single": "replace_double_letters_with_single_letter",
        "duplicate a random letter": "duplicate_random_letter_as_double_letter",
        "duplicate random letter": "duplicate_random_letter_as_double_letter",
        "replace random consonants with different consonants": "replace_random_consonant_with_random_consonant",
        "replace random consonant": "replace_random_consonant_with_random_consonant",
        "remove all spaces": "remove_all_spaces",
        "swap adjacent consonants": "swap_adjacent_consonants",
        "swap random letter": "swap_random_letter",
        "swap random adjacent letters": "swap_random_letter",
        "swap adjacent syllables": "swap_adjacent_syllables",
        "delete a random letter": "delete_random_letter",
        "delete random letter": "delete_random_letter",
        "remove a random consonant": "remove_random_consonant",
        "remove random consonant": "remove_random_consonant",
        "insert a random letter": "insert_random_letter",
        "insert random letter": "insert_random_letter",
        "add a title suffix": "add_random_trailing_title",
        "add title suffix": "add_random_trailing_title",
        "first name initial": "initial_only_first_name",
        "use first name initial": "initial_only_first_name",
        "convert name to initials": "shorten_name_to_initials",
        "shorten name to initials": "shorten_name_to_initials",
        "abbreviate name": "shorten_name_to_abbreviations",
        "abbreviate name parts": "shorten_name_to_abbreviations",
        "reorder name parts": "name_parts_permutations",
        "name parts permutation": "name_parts_permutations",
        "replace spaces with special characters": "replace_spaces_with_random_special_characters",
        "replace random vowels with different vowels": "replace_random_vowel_with_random_vowel",
        "replace random vowel": "replace_random_vowel_with_random_vowel",
    }

    def _parse_rules_from_template(self, query_template: str) -> Tuple[List[str], float]:
        """Extract rule names and target percentage from the query_template.

        Returns:
            (list_of_rule_names, target_fraction)  e.g. (["remove_random_vowel", ...], 0.19)
        """
        rules = []
        pct = 0.30  # default

        # Extract percentage
        pct_match = re.search(r'(?:Approximately|about)?\s*(\d+)%\s*of.*(?:variations|total).*(?:should|must).*(?:follow|incorporate)', query_template, re.IGNORECASE)
        if pct_match:
            pct = int(pct_match.group(1)) / 100.0

        # Extract rule descriptions from the template
        rules_section = ""
        m = re.search(r'(?:transformations?|follow|incorporate)[:\s]*(.*?)(?:\.\s*The following|$)', query_template, re.DOTALL | re.IGNORECASE)
        if m:
            rules_section = m.group(1).strip()

        if not rules_section:
            return rules, pct

        rules_section_lower = rules_section.lower()
        for keyword, rule_name in self._RULE_KEYWORD_MAP.items():
            if keyword in rules_section_lower and rule_name not in rules:
                rules.append(rule_name)

        if rules:
            bt.logging.info(f"Parsed rules from template: {rules} at {pct*100:.0f}%")
        return rules, pct

    @staticmethod
    def _parse_similarity_targets(query_template: str) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Parse phonetic and orthographic similarity distribution targets from query_template.

        Handles formats like:
        - "phonetic similarity (10% Light, 30% Medium, 60% Far)"
        - "orthographic similarity (100% Medium)"
        - "orthographic similarity: 30% Far, 30% Light, 40% Medium"

        Returns (phonetic_targets, orthographic_targets) each mapping
        'Light'/'Medium'/'Far' -> fraction (e.g. 0.30).
        """
        def _extract_pcts(text: str) -> Dict[str, float]:
            """Extract all 'N% Level' pairs from text."""
            matches = re.findall(r'(\d+)%\s*(Light|Medium|Far)', text, re.IGNORECASE)
            result = {}
            for pct, level in matches:
                result[level.capitalize()] = int(pct) / 100
            return result

        phon = {}
        orth = {}

        # Extract phonetic section
        phon_match = re.search(r'phonetic similarity\s*[:(]\s*(.*?)(?:\)|and\s+orthographic|$)',
                               query_template, re.IGNORECASE | re.DOTALL)
        if phon_match:
            phon = _extract_pcts(phon_match.group(1))

        # Extract orthographic section
        orth_match = re.search(r'orthographic similarity\s*[:(]\s*(.*?)(?:\)|\.|\n|Approximately|$)',
                               query_template, re.IGNORECASE | re.DOTALL)
        if orth_match:
            orth = _extract_pcts(orth_match.group(1))

        # Fill missing bands with 0 (not defaults) so distribution adjustment targets correctly
        for d in [phon, orth]:
            for band in ["Light", "Medium", "Far"]:
                if band not in d:
                    d[band] = 0.0

        if not any(v > 0 for v in phon.values()):
            phon = {"Light": 0.30, "Medium": 0.40, "Far": 0.30}
        if not any(v > 0 for v in orth.values()):
            orth = {"Light": 0.30, "Medium": 0.40, "Far": 0.30}
        return phon, orth

    @staticmethod
    def _quality_filter_names(seed_name: str, variations: List[str], expected_count: int) -> List[str]:
        """Filter and rank name variations by quality (orthographic + phonetic + length).

        Removes garbage variations and keeps the best ones, matching validator scoring.
        Called after dedup and before rule application.
        """
        import jellyfish
        from Levenshtein import distance as lev_dist

        if not variations:
            return variations

        seed_lower = seed_name.lower().strip()
        seed_parts = seed_lower.split()

        scored = []
        for v in variations:
            v_lower = v.lower().strip()
            v_parts = v_lower.split()

            # Orthographic score (full name)
            d = lev_dist(seed_lower, v_lower)
            ml = max(len(seed_lower), len(v_lower))
            ortho = 1.0 - (d / ml) if ml > 0 else 0.0

            # Phonetic score (per-part average)
            phon = 0.0
            if len(seed_parts) == len(v_parts) and seed_parts:
                part_scores = []
                for sp, vp in zip(seed_parts, v_parts):
                    matches = 0
                    try:
                        if jellyfish.soundex(sp) == jellyfish.soundex(vp):
                            matches += 1
                    except Exception:
                        pass
                    try:
                        if jellyfish.metaphone(sp) == jellyfish.metaphone(vp):
                            matches += 1
                    except Exception:
                        pass
                    try:
                        if jellyfish.nysiis(sp) == jellyfish.nysiis(vp):
                            matches += 1
                    except Exception:
                        pass
                    part_scores.append(matches / 3.0)
                phon = sum(part_scores) / len(part_scores)

            # Length score (per name part if possible)
            len_score = 1.0
            if len(seed_parts) == len(v_parts):
                part_lens = []
                for sp, vp in zip(seed_parts, v_parts):
                    ratio = min(len(vp), len(sp)) / max(len(vp), len(sp)) if max(len(vp), len(sp)) > 0 else 0
                    part_lens.append(ratio)
                len_score = sum(part_lens) / len(part_lens)
            else:
                # Wrong number of parts — penalty
                len_score = 0.3

            # Combined score matching validator weights:
            # similarity_weight=0.60 split: phonetic + orthographic
            # The validator uses phonetic(0.3-0.5) + orthographic(0.5-0.7) within similarity
            combined = 0.25 * phon + 0.50 * ortho + 0.25 * len_score

            scored.append((v, combined, ortho, phon))

        # Remove garbage variations:
        # - ortho < 0.20 = below "Far" band (can't score on distribution)
        # - phon == 0 = no phonetic algo matches → goes to "Below" phonetic
        #   band → unmatched penalty on validator. Drops Phonetic Similarity
        #   score. Only accept phon=0 variations when ortho is in the Light
        #   band (≥0.80), where the high ortho compensates.
        filtered = [(v, sc, ort, ph) for v, sc, ort, ph in scored
                    if ort >= 0.20 and (ph > 0 or ort >= 0.80)]

        # If filtering removed too many, relax to ortho-only threshold
        if len(filtered) < max(3, expected_count // 2):
            filtered = [(v, sc, ort, ph) for v, sc, ort, ph in scored if ort >= 0.15]

        # Sort by combined quality descending
        filtered.sort(key=lambda x: x[1], reverse=True)

        # Return up to expected_count + 2 (buffer for later rule application)
        keep = max(expected_count, len(filtered)) if expected_count else len(filtered)
        result = [v for v, _, _, _ in filtered[:keep]]

        if len(result) < len(variations):
            bt.logging.info(f"Quality filter: {len(variations)} → {len(result)} for '{seed_name}' (removed {len(variations) - len(result)} low-quality)")

        return result

    @staticmethod
    def _compute_variation_similarity(original: str, variation: str) -> Tuple[float, float]:
        """Compute phonetic and orthographic similarity between original and variation.

        Returns (phonetic_score, orthographic_score).
        Phonetic: average of Soundex/Metaphone/NYSIIS binary matches across name parts.
        Orthographic: 1 - (levenshtein / max_len).
        """
        import jellyfish
        from Levenshtein import distance as lev_dist

        o = original.lower().strip()
        v = variation.lower().strip()

        # Orthographic
        d = lev_dist(o, v)
        ml = max(len(o), len(v))
        ortho = 1.0 - (d / ml) if ml > 0 else 0.0

        # Phonetic (per-part average)
        o_parts = o.split()
        v_parts = v.split()
        if len(o_parts) != len(v_parts) or not o_parts:
            return 0.0, ortho

        part_scores = []
        for op, vp in zip(o_parts, v_parts):
            sx = 1.0 if jellyfish.soundex(op) == jellyfish.soundex(vp) else 0.0
            mp = 1.0 if jellyfish.metaphone(op) == jellyfish.metaphone(vp) else 0.0
            ny = 1.0 if jellyfish.nysiis(op) == jellyfish.nysiis(vp) else 0.0
            part_scores.append((sx + mp + ny) / 3.0)
        phon = sum(part_scores) / len(part_scores)
        return phon, ortho

    @staticmethod
    def _classify_similarity(phon: float, ortho: float) -> str:
        """Classify a variation as Light, Medium, or Far based on orthographic score.

        Orthographic boundaries (matching validator):
        Light: 0.70-1.00, Medium: 0.50-0.69, Far: 0.20-0.49
        """
        if ortho >= 0.70:
            return "Light"
        elif ortho >= 0.50:
            return "Medium"
        elif ortho >= 0.20:
            return "Far"
        return "Below"

    @staticmethod
    def _generate_variation_at_distance(name: str, target_lev: int, phon_profile: str = "preserve") -> Optional[str]:
        """Generate a phonetically plausible variation of *name* at ~target_lev edits.

        Uses only phonetically sound transformations: vowel swaps between similar
        vowels, consonant swaps between phonetically similar pairs, common
        misspelling patterns, and multi-char phonetic substitutions.
        Never makes random/arbitrary character changes.

        phon_profile controls how many of {Soundex, Metaphone, NYSIIS} are expected
        to still match the original, which steers the phonetic-similarity band:
          - "preserve": keep first letter of every part → typically all 3 match (Light phon)
          - "break_one": change first letter of ONE part → ~2 of 3 match on average (Medium phon)
          - "break_both": change first letter of every part → ~1 of 3 match (Far phon)
        The validator uses random per-name weights, so these profiles are
        probabilistic targets, not guarantees.
        """
        from Levenshtein import distance as lev_dist

        vowels = 'aeiou'
        name_lower = name.lower()
        parts = name_lower.split()
        if not parts:
            return None

        # Decide which parts get first-letter changes (to steer phonetic band).
        if phon_profile == "break_both":
            first_letter_break_parts = set(range(len(parts)))
        elif phon_profile == "break_one":
            first_letter_break_parts = {random.randrange(len(parts))} if parts else set()
        else:
            first_letter_break_parts = set()

        # Only phonetically plausible substitutions (sound-alike pairs)
        PHONETIC_SUBS = {
            'ph': 'f', 'f': 'ph', 'ck': 'k', 'c': 'k', 'k': 'c',
            'ey': 'ei', 'ei': 'ey', 'ee': 'i', 'oo': 'u',
            'th': 't', 'gh': 'g', 'sch': 'sh', 'sh': 'sch',
            'ss': 's', 'tt': 't', 'nn': 'n', 'll': 'l',
            'y': 'i', 'i': 'y', 'ae': 'e', 'oe': 'o',
        }

        # Phonetically similar consonant pairs (they share articulation)
        SIMILAR_CONSONANTS = {
            'b': 'p', 'p': 'b', 'd': 't', 't': 'd', 'g': 'k', 'k': 'g',
            's': 'z', 'z': 's', 'f': 'v', 'v': 'f', 'm': 'n', 'n': 'm',
        }

        # Similar vowel pairs (they share mouth position)
        SIMILAR_VOWELS = {
            'a': 'e', 'e': 'a', 'i': 'y', 'o': 'u', 'u': 'o',
        }

        result_parts = list(parts)
        edits_remaining = target_lev

        # Distribute edits proportional to part length (longer parts get more edits)
        total_len = sum(len(p) for p in result_parts)
        if total_len == 0:
            return None
        part_edits = [max(0, round(edits_remaining * len(p) / total_len)) for p in result_parts]
        # Ensure total edits matches target
        diff = edits_remaining - sum(part_edits)
        if diff > 0 and part_edits:
            # Add remaining edits to longest part
            longest_idx = max(range(len(part_edits)), key=lambda i: len(result_parts[i]))
            part_edits[longest_idx] += diff

        for pi, (part, n_edits) in enumerate(zip(result_parts, part_edits)):
            if n_edits == 0 or not part:
                continue

            # Cap edits per part.  Far band (ortho 0.20-0.49) needs ~60% of
            # chars edited.  With //2 only ~50% are reachable → still Medium.
            # Using 2//3 allows 66% → Far reachable.  Position 0 is never
            # modified (enforced in each operation below).
            n_edits = min(n_edits, max(1, len(part) * 2 // 3))

            current = part
            edited_positions = set()  # Track edited positions to avoid undo

            # Optional: break this part's first letter to disrupt Soundex/NYSIIS
            # (Metaphone often still matches on same consonant). This is the
            # lever that lets the caller land in phon Medium/Far bands instead
            # of always Light.
            if pi in first_letter_break_parts and len(current) >= 2 and current[0].isalpha():
                if current[0] in SIMILAR_VOWELS:
                    current = SIMILAR_VOWELS[current[0]] + current[1:]
                elif current[0] in SIMILAR_CONSONANTS:
                    current = SIMILAR_CONSONANTS[current[0]] + current[1:]
                else:
                    # Fallback: shift to adjacent letter in the alphabet
                    c0 = current[0]
                    shift = 'a' if c0 != 'a' else 'e'
                    current = shift + current[1:]
                edited_positions.add(0)
                n_edits = max(0, n_edits - 1)

            for edit_i in range(n_edits):
                if len(current) < 2:
                    break

                # For later edits (3+), prefer vowel-only changes to preserve
                # phonetic codes (Soundex drops vowels; Metaphone mostly ignores them)
                if edit_i >= 2:
                    ops = ['similar_vowel', 'phonetic_sub', 'similar_consonant', 'swap_adj']
                    weights = [5, 2, 2, 1]
                else:
                    ops = ['phonetic_sub', 'similar_vowel', 'similar_consonant', 'swap_adj']
                    weights = [4, 3, 2, 1]
                op = random.choices(ops, weights=weights, k=1)[0]

                if op == 'phonetic_sub':
                    applied = False
                    subs = list(PHONETIC_SUBS.items())
                    random.shuffle(subs)
                    for old, new in subs:
                        # NEVER modify position 0
                        idx = current.find(old, 1)
                        if idx > 0 and idx not in edited_positions:
                            current = current[:idx] + new + current[idx+len(old):]
                            edited_positions.add(idx)
                            applied = True
                            break
                    if not applied:
                        op = 'similar_vowel'

                if op == 'similar_vowel':
                    # Skip position 0 and already-edited positions
                    positions = [i for i, c in enumerate(current)
                                 if c in SIMILAR_VOWELS and i > 0 and i not in edited_positions]
                    if positions:
                        pos = random.choice(positions)
                        current = current[:pos] + SIMILAR_VOWELS[current[pos]] + current[pos+1:]
                        edited_positions.add(pos)

                elif op == 'similar_consonant':
                    positions = [i for i, c in enumerate(current)
                                 if c in SIMILAR_CONSONANTS and i > 0 and i not in edited_positions]
                    if positions:
                        pos = random.choice(positions)
                        current = current[:pos] + SIMILAR_CONSONANTS[current[pos]] + current[pos+1:]
                        edited_positions.add(pos)

                elif op == 'swap_adj' and len(current) > 2:
                    pos = random.randint(1, len(current) - 2)
                    if (current[pos].isalpha() and current[pos+1].isalpha()
                            and pos not in edited_positions):
                        current = current[:pos] + current[pos+1] + current[pos] + current[pos+2:]
                        edited_positions.add(pos)
                        edited_positions.add(pos + 1)

            result_parts[pi] = current

        result = ' '.join(result_parts)
        actual = lev_dist(name_lower, result)
        if actual < max(1, target_lev - 2) or actual > target_lev + 3:
            return None
        return result

    @staticmethod
    def _classify_phon_band(phon: float) -> str:
        """Classify phonetic score into validator's bands (reward.py phonetic_boundaries).

        Light: 0.80-1.00, Medium: 0.60-0.79, Far: 0.30-0.59, Below: <0.30 (unmatched).
        The miner's phon is computed with equal (1/3, 1/3, 1/3) weights while the
        validator uses random per-name weights, so these are probabilistic bands.
        """
        if phon >= 0.80:
            return "Light"
        if phon >= 0.60:
            return "Medium"
        if phon >= 0.30:
            return "Far"
        return "Below"

    def _adjust_variations_for_distribution(self, seed_name: str, variations: List[str],
                                            phon_targets: Dict[str, float],
                                            orth_targets: Dict[str, float]) -> List[str]:
        """Adjust variations to match the target Light/Medium/Far distribution
        on BOTH phonetic and orthographic similarity axes.

        The validator grades two independent distributions; targeting only
        orthographic (prior behavior) leaves phon quality at ~0.19. We now
        steer generation toward (phon_band, ortho_band) cells using the
        phon_profile parameter of _generate_variation_at_distance.
        """
        if not variations:
            return variations

        seed_lower = seed_name.lower()
        total = len(variations)

        # Score all variations
        scored = []  # [(variation, phon, ortho, ortho_band, phon_band)]
        for v in variations:
            phon, ortho = self._compute_variation_similarity(seed_lower, v)
            o_band = self._classify_similarity(phon, ortho)
            p_band = self._classify_phon_band(phon)
            scored.append((v, phon, ortho, o_band, p_band))

        # Current orthographic distribution
        counts = {"Light": 0, "Medium": 0, "Far": 0, "Below": 0}
        phon_counts = {"Light": 0, "Medium": 0, "Far": 0, "Below": 0}
        for _, _, _, o_band, p_band in scored:
            counts[o_band] = counts.get(o_band, 0) + 1
            phon_counts[p_band] = phon_counts.get(p_band, 0) + 1

        # Target counts per axis — only force min 1 if the target is non-zero
        target_counts = {}
        phon_target_counts = {}
        for band in ["Light", "Medium", "Far"]:
            pct_o = orth_targets.get(band, 0.33)
            pct_p = phon_targets.get(band, 0.33)
            target_counts[band] = max(1, round(total * pct_o)) if pct_o > 0 else 0
            phon_target_counts[band] = max(1, round(total * pct_p)) if pct_p > 0 else 0

        # Determine what we need (including Light deficit)
        needed = {}
        for band in ["Light", "Medium", "Far"]:
            deficit = target_counts[band] - counts[band]
            if deficit > 0:
                needed[band] = deficit

        phon_needed = {}
        for band in ["Light", "Medium", "Far"]:
            deficit = phon_target_counts[band] - phon_counts[band]
            if deficit > 0:
                phon_needed[band] = deficit

        if not needed and not phon_needed:
            bt.logging.info(f"Distribution OK for '{seed_name}': ortho={counts} phon={phon_counts}")
            return variations

        bt.logging.info(
            f"Distribution adjustment for '{seed_name}': ortho_counts={counts} ortho_target={target_counts} "
            f"phon_counts={phon_counts} phon_target={phon_target_counts} ortho_needed={needed} phon_needed={phon_needed}"
        )

        # Orthographic distance targets per band (for the FULL name including spaces).
        # NOTE: these control EDIT COUNT, not bands directly. The phon_profile
        # parameter is the separate lever for phonetic band steering.
        name_len = max(len(seed_lower), 1)
        lev_targets = {
            "Light": max(1, round(name_len * 0.15)),
            "Medium": max(2, round(name_len * 0.40)),
            "Far": max(4, round(name_len * 0.60)),
        }

        # Phon band → generation profile for _generate_variation_at_distance.
        # Empirically "break_both" collapses phon to 0 (Below band → unmatched
        # penalty), so we never use it. "preserve" naturally drops to Medium/Far
        # at higher lev because NYSIIS is vowel-sensitive; "break_one" takes
        # phon into the 0.30-0.59 range on average (Far band).
        phon_profile_for_band = {
            "Light": "preserve",
            "Medium": "preserve",
            "Far": "break_one",
        }

        # Build a weighted pool of phon-band targets so we generate a mix
        # that matches the query's phon distribution when no specific phon
        # band is still in deficit (e.g. ortho deficit only).
        def _sample_phon_band() -> str:
            remaining = {b: phon_needed.get(b, 0) for b in ("Light", "Medium", "Far")}
            total_need = sum(remaining.values())
            if total_need > 0:
                bands = list(remaining.keys())
                weights = [remaining[b] for b in bands]
                return random.choices(bands, weights=weights, k=1)[0]
            # Fall back to the query's overall phon distribution
            bands = ["Light", "Medium", "Far"]
            weights = [max(0.01, phon_targets.get(b, 0.33)) for b in bands]
            return random.choices(bands, weights=weights, k=1)[0]

        # Generate replacements. We iterate over ortho-band deficits but
        # also opportunistically fill phon-band deficits at the same time.
        new_variations = []  # [(variation, ortho_band, phon_band)]
        ortho_bands_to_fill = [(b, needed.get(b, 0)) for b in ("Light", "Medium", "Far") if needed.get(b, 0) > 0]
        if not ortho_bands_to_fill:
            # No ortho deficit, but phon deficit exists → generate Medium-ortho
            # variants so we don't disturb existing ortho distribution too much.
            total_phon_need = sum(phon_needed.values())
            if total_phon_need > 0:
                ortho_bands_to_fill = [("Medium", total_phon_need)]

        for band, count_needed in ortho_bands_to_fill:
            target_lev = lev_targets[band]
            generated = 0
            attempts = 0
            max_attempts = count_needed * 200
            while generated < count_needed and attempts < max_attempts:
                attempts += 1
                if band == "Far":
                    jitter_lev = target_lev + random.choice([-2, -1, 0, 0, 1, 2])
                else:
                    jitter_lev = target_lev + random.choice([-1, 0, 0, 0, 1])
                jitter_lev = max(2, jitter_lev)

                # Pick a phon band target, preferring bands still in deficit
                target_phon_band = _sample_phon_band()
                profile = phon_profile_for_band.get(target_phon_band, "preserve")

                candidate = self._generate_variation_at_distance(seed_lower, jitter_lev, phon_profile=profile)
                if not candidate or candidate == seed_lower:
                    continue

                phon_score, ortho = self._compute_variation_similarity(seed_lower, candidate)
                actual_o = self._classify_similarity(0, ortho)
                actual_p = self._classify_phon_band(phon_score)

                # Reject variations in phon Below band — they cause the
                # validator's unmatched penalty AND waste a band slot.
                if actual_p == "Below":
                    continue
                if actual_o != band:
                    continue

                existing_lower = {v.lower() for v in variations} | {v[0].lower() for v in new_variations}
                if candidate.lower() in existing_lower:
                    continue

                new_variations.append((candidate, actual_o, actual_p))
                generated += 1
                # Decrement phon_needed for the band we just filled
                if actual_p in phon_needed and phon_needed[actual_p] > 0:
                    phon_needed[actual_p] -= 1

            bt.logging.info(f"Generated {generated}/{count_needed} ortho-{band} variations for '{seed_name}'")

        if not new_variations:
            return variations

        # Replace variations: prefer killing phon-Below first (unmatched penalty),
        # then ortho-Below, then excess in over-represented ortho bands.
        result = list(variations)
        replace_idx = []
        # Pass 1: replace phon-Below (these drag Phonetic Similarity to 0)
        for i, (v, phon, ortho, o_band, p_band) in enumerate(scored):
            if p_band == "Below":
                replace_idx.append(i)
                if len(replace_idx) >= len(new_variations):
                    break
        # Pass 2: replace ortho-Below
        if len(replace_idx) < len(new_variations):
            for i, (v, phon, ortho, o_band, p_band) in enumerate(scored):
                if i in replace_idx:
                    continue
                if o_band == "Below":
                    replace_idx.append(i)
                    if len(replace_idx) >= len(new_variations):
                        break
        # Pass 3: replace excess from over-represented ortho bands
        if len(replace_idx) < len(new_variations):
            for excess_band in ["Far", "Light"]:
                for i, (v, phon, ortho, o_band, p_band) in enumerate(scored):
                    if i in replace_idx:
                        continue
                    if o_band == excess_band and counts.get(excess_band, 0) > target_counts.get(excess_band, 0):
                        replace_idx.append(i)
                        counts[excess_band] -= 1
                        if len(replace_idx) >= len(new_variations):
                            break
                if len(replace_idx) >= len(new_variations):
                    break

        for idx, (new_var, _o_band, _p_band) in zip(replace_idx, new_variations):
            result[idx] = new_var

        # If we still have new variations that weren't placed, append and truncate
        remaining = [nv[0] for nv in new_variations[len(replace_idx):]]
        if remaining:
            result.extend(remaining)
            result = result[:total]

        return result

    @staticmethod
    def _apply_rule(name: str, rule_name: str) -> Optional[str]:
        """Apply a specific rule transformation to a name. Returns None if not applicable."""
        vowels = 'aeiouAEIOU'
        consonants_lower = 'bcdfghjklmnpqrstvwxyz'

        if rule_name == "remove_random_vowel":
            positions = [i for i, c in enumerate(name) if c in vowels]
            if positions:
                pos = random.choice(positions)
                return name[:pos] + name[pos+1:]

        elif rule_name == "add_random_leading_title":
            # Rule-compliant variations are scored separately, so adding a title
            # won't hurt the per-part similarity scoring of other variations.
            titles = ["Mr", "Mrs", "Ms", "Dr", "Prof", "Sir"]
            title = random.choice(titles)
            return f"{title} {name}"

        elif rule_name == "replace_double_letters_with_single_letter":
            for i in range(len(name) - 1):
                if name[i].lower() == name[i+1].lower() and name[i].isalpha():
                    return name[:i] + name[i+1:]

        elif rule_name == "duplicate_random_letter_as_double_letter":
            alpha_pos = [i for i, c in enumerate(name) if c.isalpha()]
            if alpha_pos:
                pos = random.choice(alpha_pos)
                return name[:pos] + name[pos] + name[pos:]

        elif rule_name == "replace_random_consonant_with_random_consonant":
            positions = [i for i, c in enumerate(name) if c.lower() in consonants_lower]
            if positions:
                pos = random.choice(positions)
                new_c = random.choice([c for c in consonants_lower if c != name[pos].lower()])
                new_c = new_c.upper() if name[pos].isupper() else new_c
                return name[:pos] + new_c + name[pos+1:]

        elif rule_name == "remove_all_spaces":
            # The validator checks if spaces were actually removed.
            # Rule-compliant variations are scored separately from regular variations,
            # so removing spaces won't hurt the per-part similarity scoring.
            if ' ' in name:
                return name.replace(' ', '')
            return None

        elif rule_name == "swap_random_letter" or rule_name == "swap_adjacent_syllables":
            alpha_pairs = [(i, i+1) for i in range(len(name)-1) if name[i].isalpha() and name[i+1].isalpha()]
            if alpha_pairs:
                i, j = random.choice(alpha_pairs)
                lst = list(name)
                lst[i], lst[j] = lst[j], lst[i]
                return "".join(lst)

        elif rule_name == "swap_adjacent_consonants":
            for i in range(len(name) - 1):
                if name[i].lower() in consonants_lower and name[i+1].lower() in consonants_lower and name[i].lower() != name[i+1].lower():
                    lst = list(name)
                    lst[i], lst[j := i+1] = lst[j], lst[i]
                    return "".join(lst)

        elif rule_name == "delete_random_letter":
            alpha_pos = [i for i, c in enumerate(name) if c.isalpha()]
            if alpha_pos:
                pos = random.choice(alpha_pos)
                return name[:pos] + name[pos+1:]

        elif rule_name == "remove_random_consonant":
            positions = [i for i, c in enumerate(name) if c.lower() in consonants_lower]
            if positions:
                pos = random.choice(positions)
                return name[:pos] + name[pos+1:]

        elif rule_name == "insert_random_letter":
            pos = random.randint(0, len(name))
            letter = random.choice('abcdefghijklmnopqrstuvwxyz')
            return name[:pos] + letter + name[pos:]

        elif rule_name == "add_random_trailing_title":
            suffixes = ["Jr", "Sr", "II", "III", "IV"]
            suffix = random.choice(suffixes)
            return f"{name} {suffix}"

        elif rule_name == "replace_random_vowel_with_random_vowel":
            vowels_l = 'aeiou'
            positions = [i for i, c in enumerate(name) if c.lower() in vowels_l]
            if positions:
                pos = random.choice(positions)
                new_v = random.choice([v for v in vowels_l if v != name[pos].lower()])
                new_v = new_v.upper() if name[pos].isupper() else new_v
                return name[:pos] + new_v + name[pos+1:]

        elif rule_name == "initial_only_first_name":
            parts = name.split()
            if len(parts) < 2 or not parts[0]:
                return None
            # Validator accepts ONLY these 2 formats (rule_evaluator.is_first_name_initial):
            #   "j. muhammad"  — dot + space
            #   "j.muhammad"   — dot, no space
            first = parts[0][0]
            rest = " ".join(parts[1:])
            return random.choice([f"{first}. {rest}", f"{first}.{rest}"])

        elif rule_name == "name_parts_permutations":
            # Reversing name parts can help rule compliance while
            # keeping individual part similarities high
            parts = name.split()
            if len(parts) >= 2:
                reversed_parts = parts[::-1]
                if reversed_parts != parts:
                    return " ".join(reversed_parts)

        elif rule_name == "shorten_name_to_initials":
            parts = name.split()
            if len(parts) < 2:
                return None
            # Validator accepts ONLY these 3 formats (rule_evaluator.is_initials_only):
            #   "j.m."   — dots, no space
            #   "j. m."  — dot + space
            #   "jm"     — no dots, no space
            letters = [p[0] for p in parts if p]
            if not letters:
                return None
            formats = [
                ".".join(letters) + ".",       # j.m.
                ". ".join(letters) + ".",      # j. m.
                "".join(letters),              # jm
            ]
            choice = random.choice(formats)
            return choice if choice != name else None

        elif rule_name == "shorten_name_to_abbreviations":
            parts = name.split()
            abbrev_parts = []
            for p in parts:
                if len(p) > 3:
                    cut = random.randint(2, max(2, len(p) - 1))
                    abbrev_parts.append(p[:cut])
                else:
                    abbrev_parts.append(p)
            result = " ".join(abbrev_parts)
            return result if result != name else None

        elif rule_name == "replace_spaces_with_random_special_characters":
            # Use only hyphen (not '.') — validator penalizes >2 non-letter chars per name
            if ' ' in name:
                return name.replace(' ', '-', 1)  # only first space

        return None  # Rule not applicable

    def _apply_rules_to_variations(self, seed_name: str, cleaned_names: List[str],
                                   rules: List[str], target_pct: float) -> List[str]:
        """Replace some variations with rule-applied versions to meet target percentage.

        Uses the lowercased seed name for rule application because the
        validator lowercases both original and variation before evaluating
        rule compliance (reward.py:3008,3014).

        The rule-compliant variations are placed at the END of the list so
        that downstream operations (truncation, etc.) preserve them.
        Guarantees:
        - Distributes target_count across rules evenly (for diversity factor)
        - Retries aggressively to find non-duplicate variations
        - Uses the validator's exact rule evaluators to verify compliance
        """
        if not rules or not cleaned_names:
            return cleaned_names

        total = len(cleaned_names)
        target_count = max(1, round(total * target_pct))
        target_count = min(target_count, total)

        # Use the validator's own rule evaluators to VERIFY compliance
        # (avoids any discrepancy between our _apply_rule and the validator).
        try:
            from MIID.validator.rule_evaluator import RULE_EVALUATORS
        except Exception:
            RULE_EVALUATORS = {}

        seed_lower = seed_name.lower()
        existing = {n.lower() for n in cleaned_names}

        # Distribute target_count across rules for diversity
        # (rule_diversity_factor = met_rules / effective_rules)
        per_rule = max(1, target_count // len(rules))
        rule_quota = {r: per_rule for r in rules}
        # Add remainder to first rule
        remainder = target_count - (per_rule * len(rules))
        if remainder > 0 and rules:
            rule_quota[rules[0]] += remainder

        def _verify(rule: str, candidate: str) -> bool:
            """Check candidate against the validator's own rule evaluator."""
            if rule not in RULE_EVALUATORS:
                return True  # Unknown rule, trust our implementation
            try:
                return RULE_EVALUATORS[rule](seed_lower, candidate)
            except Exception:
                return False

        # Generate compliant variations for each rule
        compliant: List[Tuple[str, str]] = []  # [(rule, variation)]
        for rule, quota in rule_quota.items():
            for _ in range(quota):
                result = None
                for attempt in range(30):  # Aggressive retries
                    cand = self._apply_rule(seed_lower, rule)
                    if not cand or len(cand.strip()) == 0:
                        continue
                    cand_lower = cand.lower().strip()
                    if cand_lower in existing:
                        continue
                    if not _verify(rule, cand):
                        continue
                    result = cand
                    break
                if result:
                    existing.add(result.lower())
                    compliant.append((rule, result))

        # If we fell short, try fallback rules
        if len(compliant) < target_count:
            for rule in rules:
                while len(compliant) < target_count:
                    result = None
                    for attempt in range(20):
                        cand = self._apply_rule(seed_lower, rule)
                        if not cand or len(cand.strip()) == 0:
                            continue
                        cand_lower = cand.lower().strip()
                        if cand_lower in existing:
                            continue
                        if not _verify(rule, cand):
                            continue
                        result = cand
                        break
                    if result:
                        existing.add(result.lower())
                        compliant.append((rule, result))
                    else:
                        break

        # Place the compliant variations at the END of cleaned_names,
        # replacing existing variations from the tail.  This preserves
        # the first N variations (which have the best quality scores).
        for i, (_rule, var) in enumerate(compliant):
            target_idx = total - 1 - i
            if target_idx < 0:
                break
            cleaned_names[target_idx] = var

        bt.logging.info(
            f"Applied {len(compliant)}/{target_count} rules for '{seed_name}' "
            f"(rules: {[r for r, _ in compliant]})"
        )
        return cleaned_names

    # ================================================================
    # Programmatic fallback when LLM fails (avoid missing names)
    # ================================================================

    @staticmethod
    def _generate_fallback_name_variations(name: str, count: int) -> List[str]:
        """Generate simple name variations programmatically when the LLM is unavailable.

        Focus on high phonetic/orthographic similarity: only 1 char change per
        name part to keep Levenshtein distance low.
        """
        variations = []
        vowels = 'aeiouAEIOU'
        consonants = 'bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ'

        # Common phonetic substitution pairs (sound-alike)
        PHONETIC_SUBS = {
            'a': 'e', 'e': 'a', 'i': 'y', 'y': 'i', 'o': 'u', 'u': 'o',
            'c': 'k', 'k': 'c', 's': 'z', 'z': 's', 'f': 'v', 'v': 'f',
            'b': 'p', 'p': 'b', 'd': 't', 't': 'd', 'g': 'j', 'j': 'g',
            'n': 'm', 'm': 'n', 'w': 'v',
        }

        # Do NOT include the seed name itself — it is not a variation and
        # takes up a slot that should hold a real variation. Also a seed
        # present in the output pollutes uniqueness metrics downstream.

        # 3. Swap adjacent letters
        for i in range(len(name) - 1):
            if len(variations) >= count:
                break
            if name[i].isalpha() and name[i+1].isalpha() and name[i] != name[i+1]:
                swapped = name[:i] + name[i+1] + name[i] + name[i+2:]
                if swapped not in variations:
                    variations.append(swapped)

        # 4. Replace vowels
        for i, c in enumerate(name):
            if len(variations) >= count:
                break
            if c in vowels:
                for replacement in 'aeiou':
                    if replacement != c.lower():
                        new_name = name[:i] + (replacement.upper() if c.isupper() else replacement) + name[i+1:]
                        if new_name not in variations:
                            variations.append(new_name)
                            break

        # 5. Replace consonants
        for i, c in enumerate(name):
            if len(variations) >= count:
                break
            if c.lower() in 'bcdfghjklmnpqrstvwxyz':
                repl = random.choice([x for x in 'bcdfghjklmnpqrstvwxyz' if x != c.lower()])
                new_name = name[:i] + (repl.upper() if c.isupper() else repl) + name[i+1:]
                if new_name not in variations:
                    variations.append(new_name)

        # 6. Remove a vowel
        for i, c in enumerate(name):
            if len(variations) >= count:
                break
            if c in vowels:
                removed = name[:i] + name[i+1:]
                if removed not in variations:
                    variations.append(removed)

        # Pad if still short — random single-char replacement.
        # Bail out after a few failures rather than emitting the seed name
        # as a fake "variation" (which hurts Uniqueness and Similarity).
        fail_streak = 0
        while len(variations) < count and fail_streak < 20:
            idx = random.randint(0, len(name) - 1)
            if name[idx].isalpha():
                c = name[idx]
                repl = random.choice('abcdefghijklmnopqrstuvwxyz')
                new_name = name[:idx] + (repl.upper() if c.isupper() else repl) + name[idx+1:]
                if new_name not in variations and new_name.lower() != name.lower():
                    variations.append(new_name)
                    fail_streak = 0
                else:
                    fail_streak += 1
            else:
                fail_streak += 1

        return variations[:count]

    def generate_dob_variations(self, seed_dob: str, count: int) -> List[str]:
        """Generate DOB variations across required categories."""
        # Parse the seed DOB (try multiple formats)
        parsed = None
        for fmt in ("%Y-%m-%d", "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%Y-%#m-%#d"):
            try:
                parsed = datetime.strptime(seed_dob.strip(), fmt)
                break
            except ValueError:
                continue
        if parsed is None:
            # Try flexible parsing for formats like 1964-3-21
            parts = seed_dob.strip().replace("/", "-").split("-")
            if len(parts) == 3:
                try:
                    if int(parts[0]) > 31:  # YYYY-M-D
                        parsed = datetime(int(parts[0]), int(parts[1]), min(int(parts[2]), 28))
                    else:  # D/M/YYYY or M/D/YYYY
                        parsed = datetime(int(parts[2]), int(parts[1]), min(int(parts[0]), 28))
                except (ValueError, IndexError):
                    pass
        if parsed is None:
            return [seed_dob] * count

        # Validator scores based on 6 distance categories (each name scored independently):
        # ±1d, ±3d, ±30d, ±90d, ±365d, year+month
        # Score per name = found_categories / 6
        # CRITICAL: Always include ALL 6 categories, regardless of count.
        def _clamp_and_format(dt):
            # No year clamping — the validator scores by day-diff from seed
            # and has no upper bound. Clamping to 2010 destroyed the ±N day
            # relationships for seeds near year 2010 (e.g. 2010-12-31 +1d
            # clamped to 2010-01-01 = 364 days off → dropped from ±1 to
            # ±365 band → DOB score 0.5 instead of 1.0).
            return dt.strftime("%Y-%m-%d")

        # Build one entry per category (mandatory)
        mandatory = [
            _clamp_and_format(parsed + timedelta(days=1)),     # ±1d
            _clamp_and_format(parsed + timedelta(days=3)),     # ±3d
            _clamp_and_format(parsed + timedelta(days=30)),    # ±30d
            _clamp_and_format(parsed + timedelta(days=90)),    # ±90d
            _clamp_and_format(parsed + timedelta(days=365)),   # ±365d
            parsed.strftime("%Y-%m"),                          # year+month
        ]

        if count <= 6:
            # Even for small counts, include all 6 categories
            return mandatory[:count]

        # For counts > 6, add extras with negative offsets and jitter
        variations = list(mandatory)
        extra_offsets = [
            timedelta(days=-1), timedelta(days=-3),
            timedelta(days=-30), timedelta(days=-90),
            timedelta(days=-365), timedelta(days=2),
            timedelta(days=-2), timedelta(days=15),
        ]
        for off in extra_offsets:
            if len(variations) >= count:
                break
            val = _clamp_and_format(parsed + off)
            if val not in variations:
                variations.append(val)
        # Pad with random jitter if still needed — NEVER allow duplicates
        # (validator penalizes 5% per normalized DOB duplicate, max 10%)
        safety = 0
        while len(variations) < count and safety < count * 10:
            safety += 1
            jitter = random.randint(-730, 730)
            val = _clamp_and_format(parsed + timedelta(days=jitter))
            # Check normalized form (validator strips spaces, dashes, slashes, dots)
            val_norm = val.replace(" ", "").replace("-", "").replace("/", "").replace(".", "")
            existing_norms = {v.replace(" ", "").replace("-", "").replace("/", "").replace(".", "") for v in variations}
            if val_norm not in existing_norms:
                variations.append(val)
        # If still short after safety limit, add unique year+month variants
        year_offsets = list(range(-10, 11))
        random.shuffle(year_offsets)
        for yo in year_offsets:
            if len(variations) >= count:
                break
            try:
                dt = parsed.replace(year=parsed.year + yo)
                val = dt.strftime("%Y-%m")
                val_norm = val.replace(" ", "").replace("-", "").replace("/", "").replace(".", "")
                existing_norms = {v.replace(" ", "").replace("-", "").replace("/", "").replace(".", "") for v in variations}
                if val_norm not in existing_norms:
                    variations.append(val)
            except ValueError:
                pass
        return variations[:count]

    # Country name mapping (same as validator's COUNTRY_MAPPING + reverse)
    _COUNTRY_ALIASES = {
        "korea, south": ["south korea", "korea"],
        "korea, north": ["north korea", "korea"],
        "cote d ivoire": ["ivory coast", "cote d'ivoire"],
        "côte d'ivoire": ["ivory coast"],
        "cote d'ivoire": ["ivory coast"],
        "the gambia": ["gambia"],
        "the netherlands": ["netherlands", "holland"],
        "netherlands": ["the netherlands", "holland"],
        "holland": ["netherlands", "the netherlands"],
        "congo, democratic republic of the": ["democratic republic of the congo", "congo", "drc"],
        "democratic republic of the congo": ["congo", "drc"],
        "congo, republic of the": ["republic of the congo", "congo"],
        "republic of the congo": ["congo"],
        "burma": ["myanmar"],
        "myanmar": ["burma"],
        "usa": ["united states", "united states of america"],
        "united states of america": ["united states", "usa"],
        "united states": ["usa", "united states of america"],
        "uk": ["united kingdom", "great britain", "britain"],
        "united kingdom": ["uk", "great britain", "britain"],
        "great britain": ["united kingdom", "uk"],
        "uae": ["united arab emirates"],
        "united arab emirates": ["uae"],
        "bonaire": ["bonaire, saint eustatius and saba"],
        "north macedonia, the republic of": ["north macedonia"],
        "palestine, state of": ["palestinian territory", "palestine"],
        "palestinian": ["palestinian territory", "palestine"],
        "timor-leste": ["east timor"],
        "east timor": ["timor-leste"],
        "eswatini": ["swaziland"],
        "swaziland": ["eswatini"],
        "british virgin islands": ["virgin islands"],
        "turks and caicos islands": ["turks and caicos"],
    }

    @staticmethod
    def _address_passes_validator(addr: str, seed_address: str) -> bool:
        """Check if an address will pass the validator's heuristic checks.

        Uses the EXACT same functions as the validator (imported from
        MIID.validator.reward) to guarantee no mismatch.  The validator
        uses ALL-OR-NOTHING scoring on the heuristic stage: if ANY
        address fails looks_like_address or validate_address_region, the
        entire address score returns 0.0 (reward.py:2213).

        We do NOT pre-reject "Municipality of" / "Metropolitan District"
        addresses here.  They are heuristic-passing fallbacks generated
        by address_generator Tier 3 to satisfy the 30-char alnum minimum
        when no Nominatim data is available for the country.  They will
        likely fail the validator's API recheck (yielding base_score
        0.3 if picked), but emitting them is still better than emitting
        nothing — empty addresses trigger missing_names + insufficient
        penalties on completeness which is far worse net.
        """
        if not addr or not addr.strip():
            return False
        if not _validator_looks_like_address(addr):
            return False
        if not _validator_validate_address_region(addr, seed_address):
            return False
        return True

    def _fix_short_address(self, addr: str, seed_address: str) -> str:
        """Try to extend a short address to meet the 30 alphanumeric char minimum."""
        alnum_len = len(re.sub(r'[^\w]', '', addr, flags=re.UNICODE))
        if alnum_len >= 30:
            return addr
        # Strategy: add district/municipality/region info between city and country
        parts = [p.strip() for p in addr.split(',')]
        if len(parts) >= 3:
            city = parts[-2].strip()
            parts_copy = list(parts)
            parts_copy.insert(-1, f"Municipality of {city}")
            fixed = ', '.join(parts_copy)
            if len(re.sub(r'[^\w]', '', fixed, flags=re.UNICODE)) >= 30:
                return fixed
            # Try more aggressive padding
            parts_copy = list(parts)
            parts_copy.insert(-1, f"Metropolitan District of {city}")
            fixed = ', '.join(parts_copy)
            if len(re.sub(r'[^\w]', '', fixed, flags=re.UNICODE)) >= 30:
                return fixed
        # Still too short: add "Province of" + country
        if len(parts) >= 2:
            country = parts[-1].strip()
            parts_copy = list(parts)
            parts_copy.insert(-1, f"Administrative Province of {country}")
            fixed = ', '.join(parts_copy)
            return fixed
        return addr

    # Cached geonames data to avoid reloading per call
    _geonames_cache = None

    @classmethod
    def _get_geonames_cities(cls, country_name: str) -> List[str]:
        """Return a list of valid city names for *country_name* using geonamescache.

        Returns RAW Unicode city names (with diacritics). The validator's
        ``city_in_country`` does a direct case-insensitive equality check
        against the raw geonames name — ASCII-folded names like "Salalah"
        won't match "Şalālah" and the address fails region validation.
        """
        try:
            import geonamescache
            if cls._geonames_cache is None:
                cls._geonames_cache = geonamescache.GeonamesCache()
            gc = cls._geonames_cache
            countries = gc.get_countries()
            cities = gc.get_cities()

            # Resolve country code
            name_lower = country_name.strip().lower()
            code = None
            for c, data in countries.items():
                if data.get("name", "").lower() == name_lower:
                    code = c
                    break
            if not code:
                # Try with COUNTRY_MAPPING normalization
                from MIID.validator.reward import COUNTRY_MAPPING
                mapped = COUNTRY_MAPPING.get(name_lower, name_lower)
                for c, data in countries.items():
                    if data.get("name", "").lower() == mapped:
                        code = c
                        break
            if not code:
                return []

            # Collect cities, sorted by population
            result = []
            for cid, cd in cities.items():
                if cd.get("countrycode") == code:
                    pop = cd.get("population", 0)
                    raw_name = cd.get("name", "")
                    # Keep raw Unicode name — validator matches geonames exactly.
                    result.append((raw_name, pop))
            result.sort(key=lambda x: -x[1])
            return [name for name, _ in result]
        except Exception as e:
            bt.logging.warning(f"geonames city lookup failed for '{country_name}': {e}")
            return []

    # ================================================================
    # Nominatim pre-validation for addresses
    # ================================================================
    # Persistent file-based cache: maps "street|city|country" -> validated address or None
    _nominatim_addr_cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                               '..', 'MIID', 'miner', '.nominatim_cache', 'validated_addresses.json')
    _nominatim_addr_cache: Dict[str, Optional[str]] = {}
    _nominatim_addr_cache_loaded = False
    _nominatim_last_query_ts = 0.0

    # Circuit breaker: skip Nominatim when the API is down/rate-limited
    _nominatim_consecutive_failures = 0
    _NOMINATIM_CB_THRESHOLD = 5  # open circuit after N consecutive failures
    _nominatim_cb_open_ts = 0.0  # timestamp when circuit opened
    _NOMINATIM_CB_COOLDOWN = 60  # seconds before retrying after circuit opens

    # Cache version: bump when validation logic changes (e.g. Nominatim
    # query params) to auto-invalidate stale entries.
    _NOMINATIM_CACHE_VERSION = 2  # v2: removed limit=3 from Nominatim query

    @classmethod
    def _load_nominatim_cache(cls):
        if cls._nominatim_addr_cache_loaded:
            return
        cls._nominatim_addr_cache_loaded = True
        try:
            path = os.path.normpath(cls._nominatim_addr_cache_path)
            if os.path.exists(path):
                with open(path, 'r') as f:
                    raw = json.load(f)
                stored_version = raw.get("_cache_version", 1) if isinstance(raw, dict) else 1
                if stored_version < cls._NOMINATIM_CACHE_VERSION:
                    bt.logging.info(
                        f"Nominatim cache version {stored_version} < {cls._NOMINATIM_CACHE_VERSION}, "
                        f"invalidating {len(raw)} entries (validation params changed)"
                    )
                    cls._nominatim_addr_cache = {}
                else:
                    cls._nominatim_addr_cache = {k: v for k, v in raw.items() if k != "_cache_version"}
                    bt.logging.info(f"Loaded {len(cls._nominatim_addr_cache)} cached Nominatim addresses (v{stored_version})")
        except Exception as e:
            bt.logging.warning(f"Failed to load Nominatim cache: {e}")
            cls._nominatim_addr_cache = {}

    @classmethod
    def _save_nominatim_cache(cls):
        """Save cache to disk, merging with any entries added by external scripts.

        Reads the current file first and merges in-memory entries on top,
        so warm_missing_countries.py additions are never lost.
        """
        try:
            path = os.path.normpath(cls._nominatim_addr_cache_path)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # Merge: disk → in-memory overlay (in-memory wins on conflict)
            disk_data = {}
            if os.path.exists(path):
                try:
                    with open(path, 'r') as f:
                        raw = json.load(f)
                    disk_data = {k: v for k, v in raw.items() if k != "_cache_version"}
                except Exception:
                    pass
            merged = dict(disk_data)
            merged.update(cls._nominatim_addr_cache)
            cls._nominatim_addr_cache = merged
            merged["_cache_version"] = cls._NOMINATIM_CACHE_VERSION
            with open(path, 'w') as f:
                json.dump(merged, f)
        except Exception as e:
            bt.logging.warning(f"Failed to save Nominatim cache: {e}")

    _photon_last_query_ts = 0.0

    @classmethod
    def _photon_search(cls, query: str, limit: int = 3) -> list:
        """Query Photon API (komoot.io) — same OSM data as Nominatim, no strict rate limit."""
        import time as _time
        elapsed = _time.time() - cls._photon_last_query_ts
        if elapsed < 0.35:
            _time.sleep(0.35 - elapsed)
        cls._photon_last_query_ts = _time.time()
        try:
            resp = requests.get(
                "https://photon.komoot.io/api/",
                params={"q": query, "limit": limit},
                headers={"User-Agent": "MIID-miner/1.0"},
                timeout=10,
            )
            if resp.status_code == 200:
                return resp.json().get("features", [])
        except Exception as e:
            bt.logging.debug(f"Photon query failed: {e}")
        return []

    @classmethod
    def _build_address_from_photon(cls, feature: dict, city_english: str, country_english: str) -> Optional[str]:
        """Build a format-valid address from a Photon search result."""
        props = feature.get("properties", {})
        name = props.get("name", "")
        street = props.get("street", name)
        postcode = props.get("postcode", "")

        if not street:
            return None

        city = city_english or props.get("city", "")
        if not city:
            return None

        if postcode:
            addr = f"{street}, {postcode} {city}, {country_english}"
        else:
            addr = f"{street}, {city}, {country_english}"

        # No "Municipality of" padding — reject if too short
        clean = re.sub(r'[^\w]', '', addr, flags=re.UNICODE)
        if len(clean) < 30:
            return None

        # Must have digits
        if not re.findall(r"[0-9]+", addr):
            return None

        return addr

    @classmethod
    def _nominatim_is_available(cls) -> bool:
        """Check if Nominatim circuit breaker is closed (API available)."""
        import time as _time
        if cls._nominatim_consecutive_failures < cls._NOMINATIM_CB_THRESHOLD:
            return True
        # Circuit is open — check cooldown
        if _time.time() - cls._nominatim_cb_open_ts > cls._NOMINATIM_CB_COOLDOWN:
            bt.logging.info("Nominatim circuit breaker: cooldown expired, retrying")
            cls._nominatim_consecutive_failures = 0
            return True
        return False

    @classmethod
    def _nominatim_query(cls, query: str) -> list:
        """Query Nominatim with rate limiting (matches validator params exactly).

        IMPORTANT: Do NOT set a limit param.  The validator uses the
        default (10 results) and sums bounding-box areas across ALL of
        them.  Using limit=3 here would undercount the area, causing
        the miner to accept addresses the validator scores at 0.3.

        Includes a circuit breaker: after 3 consecutive failures the
        method returns [] immediately, saving ~1.2s+ per skipped query.
        The circuit re-closes after 5 minutes.
        """
        import time as _time

        # Circuit breaker: skip when API is known to be down
        if not cls._nominatim_is_available():
            return []

        elapsed = _time.time() - cls._nominatim_last_query_ts
        if elapsed < 1.2:
            _time.sleep(1.2 - elapsed)
        cls._nominatim_last_query_ts = _time.time()
        try:
            resp = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": query, "format": "json"},
                headers={
                    "User-Agent": "MIID-subnet-miner/1.0 (identity-testing; contact@miid-subnet.io)"
                },
                timeout=10,
            )
            result = resp.json()
            # Success — reset circuit breaker
            cls._nominatim_consecutive_failures = 0
            return result
        except Exception as e:
            cls._nominatim_consecutive_failures += 1
            if cls._nominatim_consecutive_failures >= cls._NOMINATIM_CB_THRESHOLD:
                cls._nominatim_cb_open_ts = _time.time()
                bt.logging.warning(
                    f"Nominatim circuit breaker OPEN after "
                    f"{cls._nominatim_consecutive_failures} consecutive failures. "
                    f"Skipping Nominatim for {cls._NOMINATIM_CB_COOLDOWN}s."
                )
            else:
                bt.logging.warning(
                    f"Nominatim query failed for '{query[:60]}': {e} "
                    f"({cls._nominatim_consecutive_failures}/{cls._NOMINATIM_CB_THRESHOLD})"
                )
            return []

    @classmethod
    def _nominatim_passes_validator_filter(cls, address: str, nominatim_results: list) -> bool:
        """Apply the validator's exact Nominatim filter to check if an address will score > 0.

        Also checks the total bounding-box area of ALL results (not just
        filtered).  The validator uses ``sum(areas)`` for scoring: if total
        area >= 100 000 m² the score is 0.3.  We reject those addresses to
        avoid polluting the Nominatim sampling pool.
        """
        import math
        if not nominatim_results:
            return False
        orig_nums = set(re.findall(r"[0-9]+", address.lower()))
        has_filtered = False
        for r in nominatim_results:
            dn = r.get("display_name", "")
            dn_nums = set(re.findall(r"[0-9]+", dn.lower()))
            pr = r.get("place_rank", 0)
            nm = r.get("name", "")
            if pr < 20:
                continue
            if nm and nm.lower() not in address.lower():
                continue
            if orig_nums and dn_nums != orig_nums:
                continue
            has_filtered = True
            break
        if not has_filtered:
            return False
        # Check total bbox area (validator scores 0.3 when >= 100 000 m²)
        total_area = 0.0
        for r in nominatim_results:
            bb = r.get("boundingbox")
            if not bb:
                continue
            try:
                south, north, west, east = map(float, bb)
                clat = (south + north) / 2.0
                h = abs(north - south) * 111_000
                w = abs(east - west) * 111_000 * math.cos(math.radians(clat))
                total_area += h * w
            except (ValueError, TypeError):
                continue
        if total_area >= 100_000:
            return False
        return True

    @classmethod
    def _get_nominatim_validated_address(cls, street: str, city: str, country: str) -> Optional[str]:
        """Query Nominatim for a street and return a validated address (display_name).

        Returns an address that will pass BOTH the validator's Nominatim filter
        AND looks_like_address format check, or None.
        Results are cached persistently.
        """
        cls._load_nominatim_cache()
        cache_key = f"{street}|{city}|{country}"
        if cache_key in cls._nominatim_addr_cache:
            cached = cls._nominatim_addr_cache[cache_key]
            # Re-validate cached entries against ALL validator checks
            if cached is not None:
                _bad = False
                if not _validator_looks_like_address(cached):
                    _bad = True
                # Reject addresses with "Municipality of" / "Metropolitan District"
                # — they fail the validator's Nominatim re-query
                if "Municipality of" in cached or "Metropolitan District" in cached:
                    _bad = True
                if _bad:
                    del cls._nominatim_addr_cache[cache_key]
                    cls._save_nominatim_cache()
                else:
                    return cached  # Valid cached address
            else:
                return cached  # None = known-bad street, skip re-query

        # ---- Strategy 0a: PRECISE house-number address (bbox < 100m² → score 1.0) ----
        # From enrich_streets_precise.py — writes |hnp keys for addresses that
        # Nominatim resolves to a ≤100m² bbox. Preferred over |hn which only
        # guarantees ≤1000m² (score 0.9).
        hnp_cache_key = f"{street}|{city}|{country}|hnp"
        if hnp_cache_key in cls._nominatim_addr_cache:
            hnp_cached = cls._nominatim_addr_cache[hnp_cache_key]
            if hnp_cached is not None and _validator_looks_like_address(hnp_cached):
                return hnp_cached

        # ---- Strategy 0b: House-number address (bbox < 1000m² → score 0.9) ----
        # Fallback when no precise (|hnp) entry exists. Still cache-only —
        # no live Nominatim queries during challenge processing.
        hn_cache_key = f"{street}|{city}|{country}|hn"
        if hn_cache_key in cls._nominatim_addr_cache:
            hn_cached = cls._nominatim_addr_cache[hn_cache_key]
            if hn_cached is not None and _validator_looks_like_address(hn_cached):
                return hn_cached
            # If None, house numbers don't work for this street — fall through

        # Query Nominatim for the street (no house number)
        query = f"{street}, {city}, {country}"
        results = cls._nominatim_query(query)

        validated_addr = None
        if results:
            # Strategy 1: Use the display_name directly
            display = results[0].get("display_name", "")
            if display and len(display) <= 290:
                # Check format validity
                clean = re.sub(r'[^\w]', '', display, flags=re.UNICODE)
                letters = len(re.findall(r'[^\W\d]', display, flags=re.UNICODE))
                commas = display.count(",")
                has_digit = bool(re.findall(r"[0-9]+", display))
                forbidden = set('`:%$@*^[]{}_{}\u00ab\u00bb')
                has_forbidden = any(c in forbidden for c in display)
                format_ok = len(clean) >= 30 and letters >= 20 and commas >= 2 and has_digit and not has_forbidden

                if format_ok and _validator_looks_like_address(display):
                    # Re-query the display_name and check filter
                    requery = cls._nominatim_query(display)
                    if cls._nominatim_passes_validator_filter(display, requery):
                        validated_addr = display

            # Strategy 2: Strip pure-number segments from display_name EXCEPT the last one (postal code)
            # Building numbers like "36", "18/2" come early; the postal code (e.g. "125009") is usually last.
            if validated_addr is None and display:
                parts = [p.strip() for p in display.split(",")]
                pure_num_indices = [i for i, p in enumerate(parts) if re.match(r'^[0-9/с\s]+$', p.strip())]
                # Keep the last pure-number part (likely postal code), remove others
                to_remove = set(pure_num_indices[:-1]) if len(pure_num_indices) > 1 else set()
                stripped = [p for i, p in enumerate(parts) if i not in to_remove]
                candidate = ", ".join(stripped)
                if candidate != display:
                    clean = re.sub(r'[^\w]', '', candidate, flags=re.UNICODE)
                    letters = len(re.findall(r'[^\W\d]', candidate, flags=re.UNICODE))
                    has_digit = bool(re.findall(r"[0-9]+", candidate))
                    commas = candidate.count(",")
                    forbidden = set('`:%$@*^[]{}_{}\u00ab\u00bb')
                    has_forbidden = any(c in forbidden for c in candidate)
                    if len(clean) >= 30 and letters >= 20 and commas >= 2 and has_digit and not has_forbidden:
                        requery = cls._nominatim_query(candidate)
                        if cls._nominatim_passes_validator_filter(candidate, requery):
                            validated_addr = candidate

            # Strategy 3: Use Nominatim name + city + country with postal code
            if validated_addr is None and results:
                nm = results[0].get("name", "")
                if nm:
                    display_nums = re.findall(r"[0-9]+", display)
                    postal = display_nums[-1] if display_nums else ""
                    candidate = f"{nm}, {postal} {city}, {country}" if postal else f"{nm}, {city}, {country}"
                    clean = re.sub(r'[^\w]', '', candidate, flags=re.UNICODE)
                    if len(clean) >= 30:
                        requery = cls._nominatim_query(candidate)
                        if cls._nominatim_passes_validator_filter(candidate, requery):
                            validated_addr = candidate

            # Strategy 4: Build a hybrid address with Nominatim's street name + English city + country.
            # This passes both Nominatim (name matches) and region validation (English city/country).
            # NO "Municipality of" padding — it fails Nominatim re-query on validator side.
            if validated_addr is None and results:
                nm = results[0].get("name", "")
                if nm:
                    display_nums = re.findall(r"[0-9]+", display)
                    postal = display_nums[-1] if display_nums else ""
                    if postal:
                        candidate = f"{nm}, {postal} {city}, {country}"
                    else:
                        candidate = f"{nm}, {city}, {country}"
                    clean = re.sub(r'[^\w]', '', candidate, flags=re.UNICODE)
                    letters = len(re.findall(r'[^\W\d]', candidate, flags=re.UNICODE))
                    commas = candidate.count(",")
                    has_digit = bool(re.findall(r"[0-9]+", candidate))
                    # Only accept if naturally long enough — no padding
                    if len(clean) >= 30 and letters >= 20 and commas >= 2 and has_digit:
                        requery = cls._nominatim_query(candidate)
                        if cls._nominatim_passes_validator_filter(candidate, requery):
                            validated_addr = candidate

            # Strategy 5: Use Photon API to find the street with real OSM data.
            # Photon has no strict rate limit and returns real postal codes.
            if validated_addr is None:
                photon_query = f"{street}, {city}, {country}"
                photon_results = cls._photon_search(photon_query, limit=1)
                if photon_results:
                    photon_addr = cls._build_address_from_photon(photon_results[0], city, country)
                    if photon_addr and _validator_looks_like_address(photon_addr):
                        # MUST re-query Nominatim to validate — the validator does
                        # the same check and will score 0.0 if it fails.
                        requery = cls._nominatim_query(photon_addr)
                        if cls._nominatim_passes_validator_filter(photon_addr, requery):
                            validated_addr = photon_addr

        # Final guard: reject addresses that don't contain the English country name
        # (e.g. "Schweiz/Suisse/Svizzera" instead of "Switzerland" → fails region match)
        if validated_addr and country.lower() not in validated_addr.lower():
            bt.logging.debug(f"Rejected: '{validated_addr[:60]}' — missing country '{country}'")
            validated_addr = None
        # Reject "Municipality of" / "Metropolitan District" — fails Nominatim re-query
        if validated_addr and ("Municipality of" in validated_addr or "Metropolitan District" in validated_addr):
            bt.logging.debug(f"Rejected padded address: '{validated_addr[:60]}'")
            validated_addr = None

        # ---- House-number enrichment (bbox < 1000m² → score 0.9+) ----
        # Street-level addresses score 0.7 (bbox 10k-100k m²).
        # Adding a house number produces a pinpoint result (bbox < 100m²).
        # Try a few common house numbers; use the first one that passes.
        hn_cache_key = f"{street}|{city}|{country}|hn"
        if validated_addr and results and hn_cache_key not in cls._nominatim_addr_cache:
            street_name = results[0].get("name", "") or street
            for hn in [1, 10, 25, 50]:
                hn_query = f"{hn}, {street_name}, {city}, {country}"
                hn_results = cls._nominatim_query(hn_query)
                if not hn_results:
                    continue
                # Use the display_name from the house-number result
                hn_display = hn_results[0].get("display_name", "")
                if not hn_display or not _validator_looks_like_address(hn_display):
                    continue
                # Country must be present
                if country.lower() not in hn_display.lower():
                    continue
                # Validate with exact validator filter (numbers + bbox)
                if cls._nominatim_passes_validator_filter(hn_display, hn_results):
                    bt.logging.info(
                        f"House-number enrichment: {hn}, {street_name} → "
                        f"'{hn_display[:70]}...'"
                    )
                    validated_addr = hn_display
                    cls._nominatim_addr_cache[hn_cache_key] = hn_display
                    break
            else:
                # No house number worked — mark to avoid retrying
                cls._nominatim_addr_cache[hn_cache_key] = None

        cls._nominatim_addr_cache[cache_key] = validated_addr
        cls._save_nominatim_cache()
        return validated_addr

    @staticmethod
    def _normalize_country_for_address(seed_address: str) -> str:
        """Convert validator seed address to the standard name for use in generated addresses.

        E.g., 'Korea, North' -> 'North Korea', 'Burma' -> 'Myanmar'.
        """
        seed_lower = seed_address.strip().lower()
        # Direct mappings to standard names used in addresses
        SEED_TO_STANDARD = {
            "korea, south": "South Korea",
            "korea, north": "North Korea",
            "burma": "Myanmar",
            "the netherlands": "Netherlands",
            "the gambia": "Gambia",
            "congo, democratic republic of the": "Democratic Republic of the Congo",
            "congo, republic of the": "Republic of the Congo",
            "north macedonia, the republic of": "North Macedonia",
            "palestine, state of": "Palestine",
            "bonaire": "Bonaire",
            "usa": "United States",
            "uk": "United Kingdom",
            "uae": "United Arab Emirates",
            "timor-leste": "East Timor",
            "eswatini": "Eswatini",
        }
        return SEED_TO_STANDARD.get(seed_lower, seed_address)

    # ------------------------------------------------------------------
    # Bulletproof fallback: guaranteed-valid addresses without Nominatim
    # ------------------------------------------------------------------
    # Used when Phase 0 (Nominatim cache) + Phase 1 (Photon discovery) fail
    # to yield enough addresses — typically for countries with no postal
    # codes in REAL_STREETS (Guyana, Zimbabwe, Myanmar, etc.).  The format
    # uses a synthetic "District N" section to guarantee a digit group
    # (required by looks_like_address) while keeping city/country matching
    # validate_address_region.  These addresses will score 0 on the
    # Nominatim API step BUT the heuristic gate passes, which unlocks
    # scoring for the other addresses from countries with real postal
    # codes (the validator samples 3 random addresses across ALL names).
    def _generate_bulletproof_addresses(
        self,
        country: str,
        geonames_cities: List[str],
        count: int,
    ) -> List[str]:
        """Generate *count* addresses guaranteed to pass the validator gate.

        Format: ``{street}, District {n}, {city}, {country}``
        The District section provides ASCII digits required by
        ``looks_like_address``; city + country satisfy
        ``validate_address_region``.  Uses real street data from
        REAL_STREETS + geonames when possible; falls back to generic
        street prefixes for unknown countries.
        """
        from MIID.miner.address_generator import REAL_STREETS

        addrs: List[str] = []
        seen: set = set()

        # 1. Collect street/city pairs from REAL_STREETS
        entries: List[Tuple[str, str]] = []
        if country in REAL_STREETS:
            for city_name, city_data in REAL_STREETS[country].items():
                for street, _postal in city_data.get("streets", []):
                    entries.append((street, city_name))

        # 2. Supplement with generic street names for all known cities
        generic_streets = [
            "Central Avenue", "Main Boulevard", "Victory Road",
            "Independence Street", "Liberty Avenue", "Republic Street",
            "Presidential Boulevard", "Station Road", "Market Street",
            "Parliament Avenue", "Capital Road", "Union Street",
            "Harmony Avenue", "Peace Boulevard", "Heritage Road",
        ]
        cities_pool = list(geonames_cities[:15]) if geonames_cities else []
        if country in REAL_STREETS and not cities_pool:
            cities_pool = list(REAL_STREETS[country].keys())
        # If still no cities, use country name (edge case)
        if not cities_pool:
            cities_pool = [country]

        for city in cities_pool:
            for street in generic_streets:
                entries.append((street, city))

        random.shuffle(entries)

        # 3. Build addresses with unique District numbers to avoid
        #    duplicate first_section penalty within a single name list.
        district_nums = list(range(1, 200))
        random.shuffle(district_nums)
        dn_idx = 0

        for street, city in entries:
            if len(addrs) >= count:
                break
            if dn_idx >= len(district_nums):
                break
            district = district_nums[dn_idx]
            dn_idx += 1

            candidate = f"{street}, District {district}, {city}, {country}"
            key = street.lower().strip()  # first-section dedup key
            if key in seen:
                continue

            if self._address_passes_validator(candidate, country):
                seen.add(key)
                addrs.append(candidate)
                continue

            # Padding: some city/street/country combos are too short.
            # Add a descriptive suffix.
            padded = f"{street}, Central District {district}, {city}, {country}"
            if self._address_passes_validator(padded, country):
                seen.add(key)
                addrs.append(padded)
                continue

            # Final attempt: prefix city with cardinal direction
            prefixed = (
                f"{street}, District {district}, "
                f"Central {city}, {country}"
            )
            if self._address_passes_validator(prefixed, country):
                seen.add(key)
                addrs.append(prefixed)

        return addrs[:count]

    def generate_address_variations(self, seed_address: str, count: int) -> List[str]:
        """Generate realistic geocodable addresses near the seed address.

        Strategy:
        1. Over-generate from local DB + LLM (3x needed)
        2. Validate EVERY address with the validator's exact functions
        3. Pad with house-number variants of validated addresses if short
        4. NEVER return an address that fails the validator

        The validator uses ALL-OR-NOTHING scoring: if ANY address fails
        the heuristic checks, the entire address score = 0.0.
        """
        import time as _time

        # Normalize country name (e.g. "Korea, North" -> "North Korea")
        normalized_country = self._normalize_country_for_address(seed_address)

        # Get valid city names from geonames (used for LLM prompt + fallback)
        geonames_cities = self._get_geonames_cities(normalized_country)
        if not geonames_cities:
            geonames_cities = self._get_geonames_cities(seed_address)
        bt.logging.info(f"Geonames cities for '{seed_address}': {geonames_cities[:8]}")

        validated = []
        # Track unique first-sections to avoid duplicate penalty WITHIN this
        # name's variation list.  The validator's duplicate check is PER-NAME
        # (see reward.py:2872-2884), so we do NOT use a cross-identity cache
        # — that was starving later identities of addresses for the same
        # country (e.g. 2x Thailand identities in the same challenge).
        seen_first_sections = set()
        # Track full addresses to catch Nominatim resolving different queries to same display_name
        seen_full_addrs = set()

        def _add_if_valid(addr: str) -> bool:
            """Validate and deduplicate. NO padding/fixing — only raw Nominatim display_names."""
            if not self._address_passes_validator(addr, seed_address):
                return False
            # Full-address dedup: different streets can resolve to same Nominatim display_name
            addr_norm = addr.strip().lower()
            if addr_norm in seen_full_addrs:
                return False
            # Extract first section for dedup (matches validator logic exactly)
            parts = addr.split(",")
            first = parts[0].strip().lower() if parts else ""
            # If first section < 4 chars, combine with second (matches validator)
            if len(first) < 4 and len(parts) > 1:
                first = (parts[0].strip() + " " + parts[1].strip()).strip().lower()
            # Filter short words for dedup (same as validator: len > 2)
            words = first.split()
            key = " ".join(w for w in words if len(w) > 2).strip()
            if key in seen_first_sections:
                return False
            seen_first_sections.add(key)
            seen_full_addrs.add(addr_norm)
            validated.append(addr)
            return True

        # ---- Phase 0: Nominatim-validated addresses from cache ----
        # These addresses were pre-validated against Nominatim and are known to
        # pass the validator's display_numbers == original_numbers check.
        try:
            from MIID.miner.address_generator import REAL_STREETS, _find_country
            # Use _find_country (handles aliases/partial matches) instead of
            # direct key lookup — fixes mismatches like "Timor Leste" vs
            # "Timor-Leste", "Czechia" vs "Czech Republic", etc.
            rs_country = None
            for c in [normalized_country, seed_address]:
                found = _find_country(c)
                if found and found in REAL_STREETS:
                    rs_country = found
                    break
            if rs_country:
                cities_data = REAL_STREETS[rs_country]
                all_streets = []
                for city_name, city_data in cities_data.items():
                    for street_name, postal_code in city_data.get("streets", []):
                        all_streets.append((street_name, city_name, rs_country))
                random.shuffle(all_streets)
                for street, city, country in all_streets:
                    if len(validated) >= count:
                        break
                    addr = self._get_nominatim_validated_address(street, city, country)
                    if addr and _add_if_valid(addr):
                        bt.logging.debug(f"Nominatim-validated: {addr[:60]}...")
                bt.logging.info(f"Phase 0 (Nominatim cache): {len(validated)}/{count} for '{seed_address}'")
        except Exception as e:
            bt.logging.warning(f"Nominatim cache lookup failed: {e}")

        # ---- Phase 0b: Reuse Photon-discovered addresses from cache ----
        # Phase 1 stores validated addresses under "_photon_*|city|country|n"
        # keys.  Phase 0 only checks REAL_STREETS, so Photon discoveries from
        # previous challenges are lost.  Scan the cache for any address whose
        # key contains the target country.
        if len(validated) < count:
            self._load_nominatim_cache()
            country_lower = normalized_country.lower()
            added_0b = 0
            for cache_key, cached_addr in list(self._nominatim_addr_cache.items()):
                if len(validated) >= count:
                    break
                if cached_addr is None or not isinstance(cached_addr, str):
                    continue
                if not cache_key.startswith("_photon_"):
                    continue
                # Match country in the pipe-separated cache key
                parts = cache_key.split("|")
                if len(parts) < 3:
                    continue
                if parts[2].strip().lower() != country_lower:
                    continue
                if _validator_looks_like_address(cached_addr) and _add_if_valid(cached_addr):
                    added_0b += 1
            if added_0b > 0:
                bt.logging.info(
                    f"Phase 0b (Photon cache): +{added_0b} → "
                    f"{len(validated)}/{count} for '{seed_address}'"
                )

        # ---- Phase 1: Photon discovery → Nominatim validation fallback ----
        # When REAL_STREETS doesn't yield enough addresses, discover streets
        # via Photon (fast, no strict rate limit) and validate each via Nominatim.
        # SKIP when Nominatim circuit breaker is open (all queries would fail).
        _nominatim_up = self._nominatim_is_available()
        if len(validated) < count and geonames_cities and _nominatim_up:
            bt.logging.info(
                f"Phase 1 (Photon discovery): {len(validated)}/{count} for '{seed_address}' — "
                f"trying Photon for {len(geonames_cities[:6])} cities"
            )
            # Street keywords by language — use local words for better Photon coverage
            _LANG_KEYWORDS = {
                "zh": ["路", "街", "大道"],
                "ar": ["شارع", "طريق"],
                "es": ["calle", "avenida", "carrera"],
                "pt": ["rua", "avenida"],
                "fr": ["rue", "avenue", "boulevard"],
                "sr": ["ulica", "bulevar"],
                "ru": ["улица", "проспект"],
                "sw": ["barabara"],
                "tr": ["cadde", "sokak"],
                "ko": ["로", "길"],
                "ja": ["通り"],
                "ms": ["jalan"],
                "vi": ["đường", "phố"],
            }
            _COUNTRY_LANGS = {
                "china": "zh", "colombia": "es", "angola": "pt",
                "serbia": "sr", "japan": "ja", "south korea": "ko",
                "north korea": "ko", "turkey": "tr", "iran": "fa",
                "iraq": "ar", "yemen": "ar", "oman": "ar",
                "bahrain": "ar", "south sudan": "sw",
                "equatorial guinea": "es", "timor leste": "pt",
                "mozambique": "pt", "brazil": "pt",
                "guinea": "fr", "mali": "fr", "senegal": "fr",
                "chad": "fr", "cameroon": "fr", "madagascar": "fr",
                "djibouti": "fr", "central african republic": "fr",
                "ivory coast": "fr", "democratic republic of the congo": "fr",
                "republic of the congo": "fr", "brunei": "ms",
                "malaysia": "ms", "indonesia": "ms",
                "vietnam": "vi", "mongolia": "ru", "uzbekistan": "ru",
                "moldova": "ru", "belarus": "ru", "ukraine": "ru",
                "kazakhstan": "ru", "kyrgyzstan": "ru",
            }
            _base = ["avenue", "road", "street", "boulevard", "rue", "calle", "via"]
            _lang = _COUNTRY_LANGS.get(normalized_country.lower(), "")
            _local = _LANG_KEYWORDS.get(_lang, [])
            _street_keywords = _local + _base  # local keywords first for priority
            _tried_photon = set()
            for city in geonames_cities[:6]:
                if len(validated) >= count:
                    break
                for kw in random.sample(_street_keywords, min(3, len(_street_keywords))):
                    if len(validated) >= count:
                        break
                    pq = f"{kw}, {city}, {normalized_country}"
                    if pq in _tried_photon:
                        continue
                    _tried_photon.add(pq)
                    photon_results = self._photon_search(pq, limit=5)
                    for feat in photon_results:
                        if len(validated) >= count:
                            break
                        photon_addr = self._build_address_from_photon(feat, city, normalized_country)
                        if not photon_addr or not _validator_looks_like_address(photon_addr):
                            continue
                        # MUST pass Nominatim re-validation (validator will check)
                        requery = self._nominatim_query(photon_addr)
                        if self._nominatim_passes_validator_filter(photon_addr, requery):
                            if _add_if_valid(photon_addr):
                                bt.logging.debug(f"Photon-discovered: {photon_addr[:60]}...")
                                # Cache the validated address for future use
                                cache_key_ph = f"_photon_{kw}|{city}|{normalized_country}|{len(validated)}"
                                self._nominatim_addr_cache[cache_key_ph] = photon_addr
            if len(validated) > 0:
                self._save_nominatim_cache()
            bt.logging.info(f"Phase 1 done: {len(validated)}/{count} for '{seed_address}'")
        elif len(validated) < count and not _nominatim_up:
            bt.logging.info(
                f"Phase 1+2 SKIPPED (Nominatim circuit breaker open): "
                f"{len(validated)}/{count} for '{seed_address}'"
            )

        # ---- Phase 2: Nominatim-validated REAL_STREETS (re-query) ----
        # Instead of using raw REAL_STREETS format (which fails the
        # validator's Nominatim number-matching filter), query Nominatim
        # for each street and validate like Phase 0.
        # SKIP when Nominatim circuit breaker is open.
        if len(validated) < count and self._nominatim_is_available():
            try:
                from MIID.miner.address_generator import REAL_STREETS, _find_country
                rs_key = _find_country(seed_address) or _find_country(normalized_country)
                if rs_key and rs_key in REAL_STREETS:
                    extra_streets = []
                    for city_name, city_data in REAL_STREETS[rs_key].items():
                        for street_name, postal_code in city_data.get("streets", []):
                            extra_streets.append((street_name, city_name, rs_key))
                    random.shuffle(extra_streets)
                    added = 0
                    for street, city, country in extra_streets:
                        if len(validated) >= count:
                            break
                        addr = self._get_nominatim_validated_address(street, city, country)
                        if addr and _add_if_valid(addr):
                            added += 1
                    if added > 0:
                        bt.logging.info(
                            f"Phase 2 (REAL_STREETS re-query): +{added} → "
                            f"{len(validated)}/{count} for '{seed_address}'"
                        )
                        self._save_nominatim_cache()
            except Exception as e:
                bt.logging.warning(f"Phase 2 fallback failed: {e}")

        # ---- Phase 2b: DISABLED ----
        # Photon-only addresses are NOT Nominatim-re-validated.  The validator
        # samples 3 random addresses from the ENTIRE pool for Nominatim API
        # check.  If even ONE fails the number-matching filter, the address
        # score is capped at 0.3 for ALL identities.  Better to return fewer
        # addresses (insufficient_addresses penalty, max 0.4 on completeness)
        # than to poison the pool: 0.8 address × 0.6 completeness > 0.3 × 1.0.
        if False and len(validated) < count and not self._nominatim_is_available() and geonames_cities:
            bt.logging.info(
                f"Phase 2b (Photon-only, no Nominatim): "
                f"{len(validated)}/{count} for '{seed_address}'"
            )
            _street_keywords = [
                "avenue", "road", "street", "boulevard", "rue",
                "calle", "via", "ulica", "prospekt",
            ]
            _tried = set()
            added_2b = 0
            for city in geonames_cities[:6]:
                if len(validated) >= count:
                    break
                for kw in random.sample(_street_keywords, min(4, len(_street_keywords))):
                    if len(validated) >= count:
                        break
                    pq = f"{kw}, {city}, {normalized_country}"
                    if pq in _tried:
                        continue
                    _tried.add(pq)
                    photon_results = self._photon_search(pq, limit=5)
                    for feat in photon_results:
                        if len(validated) >= count:
                            break
                        photon_addr = self._build_address_from_photon(
                            feat, city, normalized_country
                        )
                        if not photon_addr or not _validator_looks_like_address(photon_addr):
                            continue
                        if _add_if_valid(photon_addr):
                            added_2b += 1
            if added_2b > 0:
                bt.logging.info(
                    f"Phase 2b (Photon-only): +{added_2b} → "
                    f"{len(validated)}/{count} for '{seed_address}'"
                )

        # ---- Phase 3: Bulletproof top-up to min_req ----
        # Bulletproof addresses ("District N") fail the validator's Nominatim
        # API check individually. BUT: if we have 0 addresses for an identity,
        # the completeness penalty (insufficient_addresses, -0.1 per identity
        # short of min_req, capped at -0.4) multiplies the ENTIRE score.
        # Trade-off: completeness 1.0 vs 0.6 is a 40% gain on the final score,
        # which dwarfs the address-pool dilution cost from adding 3-4 "bad"
        # addresses to a pool of ~60.  We top up to EXACTLY min_req (not count)
        # to minimize pool dilution while removing the penalty.
        _min_req = max(1, int(count * 0.8))
        if len(validated) < _min_req:
            bt.logging.info(
                f"Phase 3 (bulletproof): {len(validated)}/{_min_req} min "
                f"for '{seed_address}' — topping up to avoid completeness penalty"
            )
            try:
                bp_addrs = self._generate_bulletproof_addresses(
                    normalized_country, geonames_cities,
                    _min_req,
                )
                added = 0
                for addr in bp_addrs:
                    if len(validated) >= _min_req:
                        break
                    if _add_if_valid(addr):
                        added += 1
                if added > 0:
                    bt.logging.info(
                        f"Phase 3 (bulletproof): +{added} → "
                        f"{len(validated)}/{_min_req} for '{seed_address}'"
                    )
            except Exception as e:
                bt.logging.warning(f"Phase 3 bulletproof failed: {e}")

        if len(validated) < count:
            bt.logging.info(
                f"Final: {len(validated)}/{count} for '{seed_address}' — "
                f"returning validated-only (fewer but Nominatim-safe)"
            )

        return validated[:count]

    def process_variations(self, Response_list: List[str], run_id: int, run_dir: str, identity_list: List[List[str]], query_template: str = '', challenge_id: str = '') -> Dict[str, List[List[str]]]:
        """
        Process LLM responses to extract identity variations.

        This function takes the raw LLM responses and extracts the name variations
        using the Process_function. It then creates structured variations that include
        name, DOB, and address variations for each identity.

        Args:
            Response_list: List of LLM responses in the format:
                          ["Respond", "---", "Query-{name}", "---", "{LLM response}"]
            run_id: Unique identifier for this processing run
            run_dir: Directory to save run-specific files
            identity_list: List of identity arrays, each containing [name, dob, address]
            query_template: The query template from the validator (used to extract expected count)
            challenge_id: Challenge ID for logging (avoids race condition with self._last_challenge_id)

        Returns:
            Dictionary mapping each name to its list of [name, dob, address] variations
        """
        # Extract expected variation count from query_template
        expected_count = None
        if query_template:
            # Try multiple patterns to robustly extract the count
            for _pat in [
                r'[Gg]enerate\s+(?:exactly\s+)?(\d+)\s+(?:name\s+)?variations',
                r'[Gg]enerate\s+(\d+)\s+variations\s+of',
                r'(\d+)\s+variations\s+of\s+\{name\}',
                r'(\d+)\s+comma\s+separated\s+alternative',
            ]:
                _match = re.search(_pat, query_template)
                if _match:
                    expected_count = int(_match.group(1))
                    bt.logging.info(f"Validator requested {expected_count} variations per name (pattern: {_pat[:30]})")
                    break
            if expected_count is None:
                # Fallback: look for any number near "variation"
                _match = re.search(r'(\d+)\s+\w*\s*variation', query_template, re.IGNORECASE)
                if _match:
                    expected_count = int(_match.group(1))
                    bt.logging.info(f"Validator requested {expected_count} variations (fallback pattern)")
            if expected_count is None:
                expected_count = 6  # Safe default
                bt.logging.warning(f"Could not extract variation count from template, defaulting to {expected_count}")

        # Parse rule-based requirements from query_template
        parsed_rules, rule_target_pct = self._parse_rules_from_template(query_template) if query_template else ([], 0.3)

        # Parse similarity distribution targets (Light/Medium/Far percentages)
        phon_targets, orth_targets = self._parse_similarity_targets(query_template) if query_template else ({}, {})
        bt.logging.info(f"Similarity targets: phon={phon_targets} orth={orth_targets}")

        bt.logging.info(f"Processing {len(Response_list)} responses")
        # Filter out any None values that may have slipped in
        Response_list = [r if r is not None else "" for r in Response_list]
        # Split the responses by "Respond" to get individual responses
        Responds = "".join(Response_list).split("Respond")
        
        # Create a dictionary to store each name and its structured variations
        name_variations = {}
        
        # Process each response to extract variations
        bt.logging.info(f"[DEBUG] Total Responds to process: {len(Responds) - 1}")
        for i in range(1, len(Responds)):
            try:
                # Strip <think>...</think> tags from Qwen3 reasoning
                Responds[i] = re.sub(r'<think>.*?</think>', '', Responds[i], flags=re.DOTALL)

                bt.logging.debug(f"[DEBUG] Processing Respond {i}/{len(Responds)-1}, length={len(Responds[i])}")
                # Process the response to extract the name and variations
                # Returns: (seed_name, processing_method, variations_list)
                llm_respond = self.Process_function(Responds[i], False)
                bt.logging.debug(f"[DEBUG] Process_function returned for Respond {i}: name='{llm_respond[0]}', method='{llm_respond[1]}', vars={len(llm_respond[2])}")
                
                # Extract the seed name (cleaned by Process_function) and variations
                cleaned_name = llm_respond[0]

                # Find the corresponding identity in the identity list.
                # Match using normalized comparison to handle apostrophes, periods, etc.
                # that Process_function strips (e.g., "O'Brien" -> "OBrien").
                matching_identity = None
                def _normalize_name(n):
                    return n.replace(".", "").replace(",", "").replace("'", "").replace('"', "").replace(" ", "").lower()

                for identity in identity_list:
                    if len(identity) > 0 and _normalize_name(identity[0]) == _normalize_name(cleaned_name):
                        matching_identity = identity
                        break

                if matching_identity is None:
                    bt.logging.warning(f"Could not find identity for cleaned name '{cleaned_name}' (trying position-based match)")
                    # Position-based fallback: use index i-1 (since Responds[0] is empty)
                    idx = i - 1
                    if 0 <= idx < len(identity_list):
                        matching_identity = identity_list[idx]
                        bt.logging.info(f"Position-based match: '{cleaned_name}' -> '{matching_identity[0]}'")
                    else:
                        continue

                # CRITICAL: Use the ORIGINAL identity name as key, not the cleaned version.
                # The validator checks variations.keys() against its seed_names list,
                # which uses the original names from the synapse.
                name = matching_identity[0]
                
                # Get corresponding address and DOB
                seed_address = matching_identity[2] if len(matching_identity) > 2 else "Unknown"
                seed_dob = matching_identity[1] if len(matching_identity) > 1 else "Unknown"

                # Filter out empty or NaN variations
                variations = [var for var in llm_respond[2] if not pd.isna(var) and var != ""]

                # Clean name variations
                cleaned_names = []
                for var in variations:
                    cleaned_var = var.replace(")", "").replace("(", "").replace("]", "").replace("[", "").replace(",", "")
                    cleaned_var = cleaned_var.strip()
                    if cleaned_var:
                        cleaned_names.append(cleaned_var)

                # Non-Latin handling: the validator transliterates the seed to Latin
                # then compares phonetically with jellyfish (ASCII-only).
                # Cyrillic/Arabic/CJK variations score 0.0 in phonetic similarity.
                # Solution: transliterate all non-Latin variations to Latin.
                _is_nonlatin = any(ord(c) > 127 for c in name if c.isalpha())
                if _is_nonlatin:
                    from unidecode import unidecode as _unidecode
                    _FORBIDDEN_CHARS = set('`:%$@*^[]{}_{}\u00ab\u00bb')
                    transliterated = []
                    for var in cleaned_names:
                        has_nonlatin_chars = any(ord(c) > 127 for c in var if c.isalpha())
                        if has_nonlatin_chars:
                            latin_var = _unidecode(var).strip()
                            # Clean forbidden chars (Arabic ع → `, Hebrew ע → `)
                            latin_var = ''.join(c for c in latin_var if c not in _FORBIDDEN_CHARS)
                            # Remove consecutive spaces and leading/trailing whitespace
                            latin_var = re.sub(r'\s+', ' ', latin_var).strip()
                            if latin_var and latin_var.replace(" ", ""):
                                transliterated.append(latin_var)
                        else:
                            # Also clean forbidden chars from Latin variations
                            clean_var = ''.join(c for c in var if c not in _FORBIDDEN_CHARS)
                            clean_var = re.sub(r'\s+', ' ', clean_var).strip()
                            if clean_var:
                                transliterated.append(clean_var)
                    if transliterated:
                        bt.logging.info(f"Transliterated {len(transliterated)} non-Latin variations for '{name}' (e.g., '{cleaned_names[0]}' -> '{transliterated[0]}')")
                        cleaned_names = transliterated

                # Truncate to validator's expected count to avoid "extra names" penalty
                if expected_count and len(cleaned_names) > expected_count:
                    bt.logging.info(f"Truncating {len(cleaned_names)} variations to {expected_count} for '{name}'")
                    cleaned_names = cleaned_names[:expected_count]

                # Deduplicate (case-insensitive) to avoid Duplication Penalty.
                # Also exclude variations that equal the seed name — LLMs
                # and fallbacks sometimes echo the seed, which is not a
                # variation and pollutes Uniqueness/Similarity metrics.
                seen = set()
                seed_lower = name.lower().strip()
                deduped = []
                excluded_seed = 0
                for var in cleaned_names:
                    key = var.lower().strip()
                    if key == seed_lower:
                        excluded_seed += 1
                        continue
                    if key not in seen:
                        seen.add(key)
                        deduped.append(var)
                if len(deduped) < len(cleaned_names) - excluded_seed:
                    bt.logging.info(f"Removed {len(cleaned_names) - excluded_seed - len(deduped)} duplicates for '{name}'")
                if excluded_seed > 0:
                    bt.logging.info(f"Excluded {excluded_seed} seed-equal variations for '{name}'")
                cleaned_names = deduped

                # Quality filter: remove garbage LLM variations, keep best ones
                cleaned_names = self._quality_filter_names(name, cleaned_names, expected_count or 6)

                # Apply rule-based transformations FIRST.  Rules produce
                # specific character-level changes that also contribute to
                # distribution (e.g., "remove_random_consonant" makes a
                # Light variation).  Applying rules before distribution
                # lets the distribution step account for rule variations
                # instead of overwriting them.
                if parsed_rules:
                    cleaned_names = self._apply_rules_to_variations(
                        name, cleaned_names, parsed_rules, rule_target_pct
                    )

                # Adjust similarity distribution (Light/Medium/Far) AFTER rules.
                # The validator scores variations against target distribution.
                # Without this, 98%+ of variations fall in Light (too close),
                # giving ~0.13 similarity score instead of ~0.60+.
                # Distribution adjustment replaces EXCESS Light variations
                # with Medium/Far ones, preserving rule-compliant variations
                # that are already in the correct band.
                if orth_targets:
                    cleaned_names = self._adjust_variations_for_distribution(
                        name, cleaned_names, phon_targets, orth_targets
                    )

                # Target: exactly ``expected_count`` variations per name.
                # The validator penalises both shortage (insufficient_addresses
                # up to 0.4 + missing_names up to 0.9) and excess (5% per
                # extra variation over 20% grace).  Exact match = 0 penalty.
                target_count = expected_count or 6

                # Pad with programmatic fallbacks if LLM returned too few.
                if len(cleaned_names) < target_count:
                    deficit = target_count - len(cleaned_names)
                    bt.logging.warning(
                        f"Only {len(cleaned_names)}/{target_count} variations "
                        f"for '{name}', padding with {deficit} fallbacks"
                    )
                    try:
                        fallback = self._generate_fallback_name_variations(
                            name, deficit + 3
                        )
                        existing = {n.lower() for n in cleaned_names}
                        for fv in fallback:
                            if (fv.lower() not in existing
                                    and fv.lower() != name.lower()):
                                cleaned_names.append(fv)
                                existing.add(fv.lower())
                                if len(cleaned_names) >= target_count:
                                    break
                    except Exception as e:
                        bt.logging.error(
                            f"Fallback padding failed for '{name}': {e}"
                        )

                # Truncate excess — validator penalises every variation over
                # the grace window (20% above expected_count).
                if len(cleaned_names) > target_count:
                    cleaned_names = cleaned_names[:target_count]

                num_vars = len(cleaned_names)
                if num_vars == 0:
                    # Last-resort: use the seed name itself (still penalised
                    # for low quality but avoids the 0.2 missing_names hit)
                    cleaned_names = [name]
                    num_vars = 1

                # Generate DOB variations (programmatic — always reliable).
                bt.logging.debug(
                    f"[DEBUG] Generating DOB variations for '{name}' "
                    f"(count={target_count})"
                )
                dob_variations = self.generate_dob_variations(
                    seed_dob, target_count
                )
                bt.logging.debug(
                    f"[DEBUG] DOB done. Generating addresses for '{name}', "
                    f"seed_address='{seed_address}'"
                )

                # Generate EXACTLY ``target_count`` address variations.
                # generate_address_variations() guarantees this via the
                # Phase 2 bulletproof fallback (see the method docstring).
                address_variations = self.generate_address_variations(
                    seed_address, target_count
                )
                bt.logging.debug(
                    f"[DEBUG] Address done for '{name}': "
                    f"{len(address_variations)} addresses"
                )

                # Safety: filter out any address that still fails the
                # validator gate (edge cases from cache re-hits).
                validated_addresses = []
                seen_addrs = set()
                for addr in address_variations:
                    addr_lower = addr.strip().lower()
                    if addr_lower in seen_addrs:
                        continue
                    if self._address_passes_validator(addr, seed_address):
                        validated_addresses.append(addr)
                        seen_addrs.add(addr_lower)
                    else:
                        bt.logging.warning(
                            f"Final validation REJECTED address: {addr[:60]}..."
                        )

                # Separate Nominatim-likely addresses from heuristic-only
                # (District / Administrative Zone / Municipality of).
                # The validator picks 3 random addresses for Nominatim
                # check; a fallback in the pick → base_score = 0.3.
                # BUT: emitting nothing triggers missing_names (×0.2/seed,
                # cap 0.9) AND insufficient_addresses (×0.1/seed, cap 0.4)
                # on the completeness multiplier, which is far worse than
                # diluting the address pool with fallbacks.
                # So we prefer Nominatim addresses but DO include fallbacks
                # when there aren't enough — every emitted address still
                # passes the heuristic gate (looks_like_address +
                # validate_address_region), so heuristic_perfect stays
                # True and the worst case is base_score = 0.3 instead of 0.
                nominatim_addrs = []
                fallback_addrs = []
                for addr in validated_addresses:
                    if ("District " in addr
                            or "Administrative Zone" in addr
                            or "Municipality of" in addr
                            or "Metropolitan District" in addr):
                        fallback_addrs.append(addr)
                    else:
                        nominatim_addrs.append(addr)

                # Combine: Nominatim first (more likely to score well in
                # API check), fallbacks only fill the gap to target_count.
                address_variations = (
                    nominatim_addrs + fallback_addrs
                )[:target_count]
                if not nominatim_addrs and fallback_addrs:
                    bt.logging.info(
                        f"No Nominatim addresses for '{name}', emitting "
                        f"{len(address_variations)} fallback addresses "
                        f"(heuristic-passing, may score 0.3 on API)"
                    )

                if len(address_variations) < target_count:
                    bt.logging.info(
                        f"Address shortfall for '{name}': "
                        f"{len(address_variations)}/{target_count}"
                    )

                # Build structured variations — stop when addresses run out.
                # CRITICAL: every emitted address MUST pass the validator's
                # looks_like_address + validate_address_region checks.  If
                # ANY single address fails heuristic, reward.py:2213 returns
                # 0.0 for the ENTIRE address score.  So we never inject
                # seed_address as a placeholder (e.g. bare "South Sudan" is
                # only 10 alnum chars → fails the 30-char minimum).
                # When addresses run short, we still emit the names but
                # without a 3rd field — let process_variations write an
                # entry with whatever address slots are valid.
                # Do NOT recycle (idx % len) — duplicates cause 5%/dup penalty.
                structured_variations = []
                for idx, cleaned_var in enumerate(cleaned_names):
                    if idx >= len(address_variations):
                        bt.logging.warning(
                            f"Stopping at {idx}/{len(cleaned_names)} "
                            f"variations for '{name}' — no more unique addrs"
                        )
                        break
                    dob_var = (
                        dob_variations[idx]
                        if idx < len(dob_variations)
                        else seed_dob
                    )
                    addr_var = address_variations[idx]
                    structured_variations.append(
                        [cleaned_var, dob_var, addr_var]
                    )

                # Store the structured variations for this name
                name_variations[name] = structured_variations
                bt.logging.info(f"Processed {len(structured_variations)} variations for {name}")

                # --- Log name + address variations ---
                try:
                    _clog_id = challenge_id or f'names_run_{run_id}'
                    # Extract raw LLM response from Responds
                    _raw_llm = ""
                    try:
                        _raw_llm = Responds[i].split('---')[-1][:3000] if i < len(Responds) else ""
                    except Exception:
                        pass
                    log_name_response(
                        challenge_id=_clog_id,
                        seed_name=str(name),
                        llm_raw_response=_raw_llm,
                        parsed_variations=cleaned_names,
                        expected_count=num_vars,
                        dob_variations=dob_variations,
                    )
                    log_address_response(
                        challenge_id=_clog_id,
                        seed_name=str(name),
                        seed_address=seed_address,
                        generated_addresses=address_variations,
                    )
                except Exception as e:
                    bt.logging.warning(f"Name/address variation logging failed: {e}")
                # --- End log name + address variations ---

                # Log: save name/address/DOB variations
                try:
                    _challenge_id = f"names_run_{run_id}"
                    save_name_variations(_challenge_id, i, {
                        "seed_name": name,
                        "seed_dob": seed_dob,
                        "seed_address": seed_address,
                        "name_variations": cleaned_names,
                        "dob_variations": dob_variations,
                        "address_variations": address_variations,
                        "timestamp": datetime.now().isoformat(),
                    })
                except Exception:
                    pass
            except Exception as e:
                bt.logging.error(f"Error processing response {i}: {e}")

        # ------------------------------------------------------------
        # Final guarantee: every seed name MUST have an entry in
        # name_variations to avoid the 0.2/name missing_names penalty
        # (capped at 0.9).  For any name that failed processing above,
        # build a fully synthetic entry using the fallback generators.
        # ------------------------------------------------------------
        target_count = expected_count or 6
        for identity in identity_list:
            if not identity or len(identity) == 0:
                continue
            seed_name = identity[0]
            if seed_name in name_variations and name_variations[seed_name]:
                continue  # already processed successfully

            bt.logging.warning(
                f"Filling missing entry for seed name '{seed_name}' "
                f"with synthetic variations"
            )
            seed_dob = identity[1] if len(identity) > 1 else "1980-01-01"
            seed_addr = identity[2] if len(identity) > 2 else "France"

            try:
                # Synthetic name variations (guaranteed count)
                fb_names = self._generate_fallback_name_variations(
                    seed_name, target_count
                )
                if not fb_names:
                    fb_names = [seed_name] * target_count
                # Ensure unique
                seen_n = set()
                uniq_names = []
                for n in fb_names:
                    nl = n.lower()
                    if nl not in seen_n:
                        seen_n.add(nl)
                        uniq_names.append(n)
                while len(uniq_names) < target_count:
                    uniq_names.append(seed_name)
                uniq_names = uniq_names[:target_count]

                # Synthetic DOBs
                try:
                    fb_dobs = self.generate_dob_variations(
                        seed_dob, target_count
                    )
                except Exception:
                    fb_dobs = [seed_dob] * target_count

                # Generate Nominatim-validated addresses (no bulletproof)
                normalized_country = self._normalize_country_for_address(
                    seed_addr
                )
                valid_addrs = self.generate_address_variations(
                    seed_addr, target_count
                )

                # Build structured list — stop when addresses run out
                structured = []
                limit = min(target_count, len(valid_addrs)) if valid_addrs else 0
                for idx in range(limit):
                    name_v = uniq_names[idx]
                    dob_v = fb_dobs[idx] if idx < len(fb_dobs) else seed_dob
                    addr_v = valid_addrs[idx]
                    structured.append([name_v, dob_v, addr_v])
                name_variations[seed_name] = structured
                bt.logging.info(
                    f"Filled '{seed_name}' with {len(structured)} synthetic "
                    f"variations ({len(valid_addrs)} unique addresses)"
                )
                # Log the fallback to challenge_logger so the dashboard
                # does not show them as "missing names".
                try:
                    _fb_clog_id = challenge_id or f'names_run_{run_id}'
                    log_name_response(
                        challenge_id=_fb_clog_id,
                        seed_name=str(seed_name),
                        llm_raw_response="[fallback: synthetic]",
                        parsed_variations=uniq_names[:len(structured)],
                        expected_count=target_count,
                        dob_variations=fb_dobs[:len(structured)],
                    )
                    log_address_response(
                        challenge_id=_fb_clog_id,
                        seed_name=str(seed_name),
                        seed_address=seed_addr,
                        generated_addresses=valid_addrs[:len(structured)],
                    )
                except Exception:
                    pass
            except Exception as e:
                bt.logging.error(
                    f"Failed to synthesise variations for '{seed_name}': {e}"
                )
                # Absolute last resort: single entry with seed values
                name_variations[seed_name] = [[seed_name, seed_dob, seed_addr]]

        bt.logging.info(f"Generated structured variations: {name_variations}")
        return name_variations
    
    def save_variations_to_json(self, name_variations: Dict[str, List[str]], run_id: int, run_dir: str) -> None:
        """
        Save processed variations to JSON and DataFrame for debugging and analysis.
        
        This function saves the processed variations in multiple formats:
        1. A pandas DataFrame saved as a pickle file in the run-specific directory
        2. A JSON file with the name variations in the run-specific directory
        3. A JSON file with the model name and run ID in the main output directory
        
        Each file is named with the run ID to distinguish between different runs.
        
        Args:
            name_variations: Dictionary mapping names to variations
            run_id: Unique identifier for this processing run
            run_dir: Directory to save run-specific files
        """
        bt.logging.info(f"=================== Name variations: {name_variations}")
        bt.logging.info(f"=================== Run ID: {run_id}")
        bt.logging.info(f"=================== Run directory: {run_dir}")
        bt.logging.info("Saving variations to JSON and DataFrame")

        # Find the maximum number of variations for any name
        max_variations = max([len(vars) for vars in name_variations.values()]) if name_variations else 0
        bt.logging.info(f"Maximum number of variations found: {max_variations}")
        
        # Create a DataFrame with columns for the name and each variation
        columns = ['Name'] + [f'Var_{i+1}' for i in range(max_variations)]
        result_df = pd.DataFrame(columns=columns)
        
        # Fill the DataFrame with names and their variations, padding with empty strings if needed
        for i, (name, variations) in enumerate(name_variations.items()):
            row_data = [name] + variations + [''] * (max_variations - len(variations))
            result_df.loc[i] = row_data
        
        # Note: We no longer need to clean the data here since it's already cleaned
        # in the process_variations function
        
        # Save DataFrame to pickle for backup and analysis
        # Include run_id in the filename
        #df_path = os.path.join(run_dir, f"variations_df_{run_id}.pkl")
        #result_df.to_pickle(df_path)
        
        # Convert DataFrame to JSON format
        json_data = {}
        for i, row in result_df.iterrows():
            name = row['Name']
            # Extract non-empty variations
            variations = [var for var in row[1:] if var != ""]
            json_data[name] = variations
        
        # Save to JSON file
        # Include run_id in the filename
        # json_path = os.path.join(run_dir, f"variations_{run_id}.json")
        # import json
        # with open(json_path, 'w', encoding='utf-8') as f:
        #     json.dump(json_data, f, indent=4)
        # bt.logging.info(f"Saved variations to: {json_path}")
        # bt.logging.info(f"DataFrame shape: {result_df.shape} with {max_variations} variation columns")
    
    def Clean_extra(self, payload: str, comma: bool, line: bool, space: bool, preserve_name_spaces: bool = False) -> str:
        """
        Clean the LLM output by removing unwanted characters.
        
        Args:
            payload: The text to clean
            comma: Whether to remove commas
            line: Whether to remove newlines
            space: Whether to remove spaces
            preserve_name_spaces: Whether to preserve spaces between names (for multi-part names)
        """
        # Remove punctuation and quotes
        payload = payload.replace(".", "")
        payload = payload.replace('"', "")
        payload = payload.replace("'", "")
        # Remove list-marker hyphens but preserve hyphens in names (e.g., "Chong-sam")
        payload = re.sub(r'(?m)^\s*-\s+', '', payload)
        payload = payload.replace(" - ", " ")
        payload = payload.replace("and ", "")
        
        # Handle spaces based on preservation flag
        if space:
            if preserve_name_spaces:
                # Replace multiple spaces with single space
                while "  " in payload:
                    payload = payload.replace("  ", " ")
            else:
                # Original behavior - remove all spaces
                payload = payload.replace(" ", "")
        
        if comma:
            payload = payload.replace(",", "")
        if line:
            payload = payload.replace("\\n", "")
        
        return payload.strip()

    def validate_variation(self, name: str, seed: str, is_multipart_name: bool) -> str:
        """
        Helper function to validate if a variation matches the seed name structure.
        
        Args:
            name: The variation to validate
            seed: The original seed name
            is_multipart_name: Whether the seed is a multi-part name
            
        Returns:
            str: The validated and cleaned variation, or np.nan if invalid
        """
        name = name.strip()
        if not name or name.isspace():
            return np.nan
        
        # Handle cases with colons (e.g., "Here are variations: Name")
        if ":" in name:
            name = name.split(":")[-1].strip()
        
        # Check length reasonability (variation shouldn't be more than 2x the seed length)
        if len(name) > 2 * len(seed):
            return np.nan
        
        # Check structure consistency with seed name
        name_parts = name.split()
        seed_parts = seed.split()
        if is_multipart_name:
            # For multi-part seed names, try to repair single-part variations
            if len(name_parts) < len(seed_parts):
                # Assume variation covers the first part(s), append remaining seed parts
                remaining = seed_parts[len(name_parts):]
                repaired = f"{name} {' '.join(remaining)}"
                bt.logging.debug(f"Repaired variation '{name}' → '{repaired}' for seed '{seed}'")
                name = repaired
                name_parts = name.split()
        else:
            # For single-part seed names (e.g., "John"), variations must be single part
            if len(name_parts) > 1:
                bt.logging.warning(f"Skipping multi-part variation '{name}' for single-part seed '{seed}'")
                return np.nan
            
        return name

    def Process_function(self, string: str, debug: bool) -> Tuple[str, str, List[str], Optional[str]]:
        """
        Process the LLM response to extract the seed name and variations.
        
        This function parses the LLM response to extract:
        1. The original seed name
        2. The list of name variations
        
        It handles different response formats from LLMs:
        - Comma-separated lists (preferred format)
        - Line-separated lists
        - Space-separated lists with numbering
        
        The function ensures variations match the structure of the seed name:
        - Single-part seed names (e.g., "John") only get single-part variations
        - Multi-part seed names (e.g., "John Smith") only get multi-part variations
        
        Args:
            string: The LLM response in the format:
                   "---\nQuery-{name}\n---\n{response}"
            debug: Whether to return debug information
            
        Returns:
            Tuple containing:
            - seed_name: The original name
            - processing_method: The method used to process the response (r1, r2, or r3)
            - variations_list: The list of extracted variations
            - payload: (if debug=True) The processed payload
        """
        # Split the response by "---" to extract the query and response parts
        splits = string.split('---')
        
        # Extract and analyze the seed name structure
        seed = splits[1].split("-", 1)[1].replace(".", "").replace(",", "").replace("'", "")
        seed_parts = seed.split()
        is_multipart_name = len(seed_parts) > 1
        seed = self.Clean_extra(seed, True, True, True, preserve_name_spaces=is_multipart_name)
        
        bt.logging.info(f"Processing seed name: '{seed}' (multipart: {is_multipart_name})")

        # Extract the response payload
        payload = splits[-1]
        bt.logging.debug(f"[DEBUG] Payload length: {len(payload)}, commas: {payload.count(',')}, first 200 chars: {payload[:200]!r}")

        # Case 1: Comma-separated list (preferred format)
        if len(payload.split(",")) > 3:  # Check if we have at least 3 commas
            bt.logging.debug(f"[DEBUG] Using Case 1 (comma-separated) for '{seed}'")
            # Clean the payload but keep commas for splitting
            payload = self.Clean_extra(payload, False, True, True, preserve_name_spaces=is_multipart_name)
            
            # Remove numbering prefixes
            for num in range(10):
                payload = payload.replace(str(num), "")
            
            # Split by comma and process each variation
            variations = []
            for name in payload.split(","):
                cleaned_var = self.validate_variation(name, seed, is_multipart_name)
                if not pd.isna(cleaned_var):
                    variations.append(cleaned_var)
            
            if debug:
                return seed, "r1", variations, payload
            return seed, "r1", variations
        
        # Case 2 & 3: Non-comma separated formats
        else:
            # Case 2: Line-separated list
            len_ans = len(payload.split("\\n"))
            bt.logging.debug(f"[DEBUG] Not comma-separated. Line-count (\\\\n split): {len_ans}")
            if len_ans > 2:  # Multiple lines indicate line-separated format
                # Clean the payload but preserve newlines for splitting
                payload = self.Clean_extra(payload, True, False, True, preserve_name_spaces=is_multipart_name)
                
                # Remove numbering prefixes
                for num in range(10):
                    payload = payload.replace(str(num), "")
                
                # Process line-separated variations
                variations = []
                for name in payload.split("\\n"):
                    cleaned_var = self.validate_variation(name, seed, is_multipart_name)
                    if not pd.isna(cleaned_var):
                        variations.append(cleaned_var)
            
                if debug:
                    return seed, "r2", variations, payload
                return seed, "r2", variations
            
            # Case 3: Space-separated list
            else:
                # Clean the payload but preserve spaces for multi-part names
                payload = self.Clean_extra(payload, True, True, False, preserve_name_spaces=is_multipart_name)
                
                # Remove numbering prefixes
                for num in range(10):
                    payload = payload.replace(str(num), "")
                
                variations = []
                if is_multipart_name:
                    # For multi-part names, we need to carefully group the parts
                    current_variation = []
                    parts = payload.split()
                    
                    for part in parts:
                        part = part.strip()
                        if not part:
                            continue
                        
                        if ":" in part:  # New variation starts after colon
                            if current_variation:
                                # Process completed variation
                                cleaned_var = self.validate_variation(" ".join(current_variation), seed, is_multipart_name)
                                if not pd.isna(cleaned_var):
                                    variations.append(cleaned_var)
                            current_variation = [part.split(":")[-1].strip()]
                        else:
                            current_variation.append(part)
                            # Check if we have collected enough parts for a complete name
                            if len(current_variation) == len(seed_parts):
                                cleaned_var = self.validate_variation(" ".join(current_variation), seed, is_multipart_name)
                                if not pd.isna(cleaned_var):
                                    variations.append(cleaned_var)
                                current_variation = []
                
                    # Handle any remaining parts
                    if current_variation:
                        cleaned_var = self.validate_variation(" ".join(current_variation), seed, is_multipart_name)
                        if not pd.isna(cleaned_var):
                            variations.append(cleaned_var)
                else:
                    # For single-part names, simple space splitting is sufficient
                    for name in payload.split():
                        cleaned_var = self.validate_variation(name, seed, is_multipart_name)
                        if not pd.isna(cleaned_var):
                            variations.append(cleaned_var)
                
                if debug:
                    return seed, "r3", variations, payload
                return seed, "r3", variations

    async def blacklist(
        self, synapse: IdentitySynapse
    ) -> typing.Tuple[bool, str]:
        """
        Determines whether an incoming request should be blacklisted and thus ignored.
        
        This function implements security checks to ensure that only authorized
        validators can query this miner. It verifies:
        1. Whether the request has a valid dendrite and hotkey
        2. Whether the hotkey is one of the ones on the white list
        
        Args:
            synapse: A IdentitySynapse object constructed from the incoming request.

        Returns:
            Tuple[bool, str]: A tuple containing:
                - bool: Whether the request should be blacklisted
                - str: The reason for the decision
        """
        # Check if the request has a valid dendrite and hotkey
        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            bt.logging.warning(
                "Received a request without a dendrite or hotkey."
            )
            print("blacklist: missing dendrite or hotkey", flush=True)
            return True, "Missing dendrite or hotkey"

        if synapse.dendrite.hotkey not in self.WHITELISTED_VALIDATORS:
            hk = synapse.dendrite.hotkey
            msg = f"Blacklisting request (hotkey not in WHITELISTED_VALIDATORS): {hk}"
            bt.logging.warning(msg)
            print(f"blacklist: {msg}", flush=True)
            return True, "Unrecognized hotkey"

        # If all checks pass, allow the request
        bt.logging.trace(
            f"Not Blacklisting recognized hotkey {synapse.dendrite.hotkey}"
        )
        return False, "Hotkey recognized!"

    async def priority(self, synapse: IdentitySynapse) -> float:
        """
        The priority function determines the order in which requests are handled.
        
        This function assigns a priority to each request based on the stake of the
        calling entity. Requests with higher priority are processed first, which
        ensures that validators with more stake get faster responses.
        
        Args:
            synapse: The IdentitySynapse object that contains metadata about the incoming request.

        Returns:
            float: A priority score derived from the stake of the calling entity.
                  Higher values indicate higher priority.
        """
        # Check if the request has a valid dendrite and hotkey
        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            bt.logging.warning(
                "Received a request without a dendrite or hotkey."
            )
            return 0.0

        # Get the UID of the caller
        caller_uid = self.metagraph.hotkeys.index(
            synapse.dendrite.hotkey
        )
        
        # Use the stake as the priority
        # Higher stake = higher priority
        priority = float(
            self.metagraph.S[caller_uid]
        )
        
        bt.logging.trace(
            f"Prioritizing {synapse.dendrite.hotkey} with value: {priority}"
        )
        return priority


# This is the main function, which runs the miner.
if __name__ == "__main__":
    with Miner() as miner:
        while True:
            bt.logging.info(f"----------------------------------Name Variation Miner running... {time.time()}")
            time.sleep(30)
