






















































































































    # 9. .asi v2 binary round-trip + tamper CRC rejection + BYTECODE 0x05 rejection
    with tempfile.TemporaryDirectory() as td:
        asi_path = Path(td) / "staged_memory.asi"
        mf.pack_asi_v2(asi_path)
        sha_orig = mf.bank_sha256()
        mf_loaded = NativeMemoryFabric.load_asi_v2(asi_path, d_k=16, d_v=16, d_ctx=8)
        assert mf_loaded.bank_sha256() == sha_orig, "Loaded .asi SHA-256 mismatch!"
        mf_loaded.close()

        # Inject legacy BYTECODE section 0x05 -> must reject!
        bad_bc_path = Path(td) / "bad_bytecode.asi"
        mf.pack_asi_v2(bad_bc_path, inject_legacy_bytecode_test=True)
        try:
            NativeMemoryFabric.load_asi_v2(bad_bc_path, d_k=16, d_v=16, d_ctx=8)
            raise AssertionError("Legacy BYTECODE section 0x05 should be rejected")
        except ValueError as e:
            assert "BYTECODE" in str(e)

        # Flip 1 byte in payload -> CRC/SHA check must reject!
        data = bytearray(asi_path.read_bytes())
        data[8192 + 64] ^= 0xFF
        tampered_path = Path(td) / "tampered.asi"
        tampered_path.write_bytes(data)
        try:
            NativeMemoryFabric.load_asi_v2(tampered_path, d_k=16, d_v=16, d_ctx=8)
            raise AssertionError("Tampered cartridge must be rejected")
        except ValueError:
            pass

    # 10. Read-only receipt & audit zero-mutation invariant
    sha_before = mf.bank_sha256()
    ok, sha_aud, bad = mf.audit_integrity(emit_receipt=True)
    receipts = mf.read_receipts(after_seq=0, max_count=500)
    sha_after = mf.bank_sha256()
    assert ok and bad == 0 and sha_before == sha_aud == sha_after
    assert len(receipts) >= 10
    mf.close()
    print(f"STAGE4_NATIVE_C_UNIT_PASS: {len(receipts)} native receipts, .asi pack/load/tamper/0x05 rejection verified")


if __name__ == "__main__":
    main()