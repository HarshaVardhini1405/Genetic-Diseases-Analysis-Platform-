// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title HealthRecordRegistry
 * @dev Educational integrity registry. Stores only a digest and timestamp.
 *      Never store genetic or medical records or personal identifiers on-chain.
 */
contract HealthRecordRegistry {
    struct RecordProof {
        bytes32 digest;
        uint256 timestamp;
        address submittedBy;
        bool exists;
    }

    mapping(bytes32 => RecordProof) private proofs;

    event ProofRegistered(
        bytes32 indexed recordReference,
        bytes32 digest,
        address indexed submittedBy,
        uint256 timestamp
    );

    function registerProof(bytes32 recordReference, bytes32 digest) external {
        require(recordReference != bytes32(0), "Invalid reference");
        require(digest != bytes32(0), "Invalid digest");
        require(!proofs[recordReference].exists, "Reference already registered");

        proofs[recordReference] = RecordProof({
            digest: digest,
            timestamp: block.timestamp,
            submittedBy: msg.sender,
            exists: true
        });

        emit ProofRegistered(recordReference, digest, msg.sender, block.timestamp);
    }

    function verifyProof(
        bytes32 recordReference,
        bytes32 digest
    ) external view returns (bool) {
        RecordProof memory proof = proofs[recordReference];
        return proof.exists && proof.digest == digest;
    }

    function getProof(
        bytes32 recordReference
    ) external view returns (bytes32 digest, uint256 timestamp, address submittedBy, bool exists) {
        RecordProof memory proof = proofs[recordReference];
        return (
            proof.digest,
            proof.timestamp,
            proof.submittedBy,
            proof.exists
        );
    }
}
