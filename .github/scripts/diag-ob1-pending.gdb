# Diagnosis only (ferrompi D-41): run by gdb against a hung rank, prints
# ob1's queue of fragments held for a communicator that was not ready yet and
# every communicator's index, extended context id, flags and PML state. Needs
# an Open MPI built with debug info (diag-build-ompi.sh). Header types:
# 0x41 MATCH, 0x42 RNDV, 0x43 RGET, 0x4a CID; flag 0x1000 is PML_ADDED.
set pagination off
set confirm off
set print pretty off
printf "pending_length=%lu\n", (unsigned long) mca_pml_ob1.non_existing_communicator_pending.opal_list_length
set $s = (opal_list_item_t *) &mca_pml_ob1.non_existing_communicator_pending.opal_list_sentinel
set $it = (opal_list_item_t *) $s->opal_list_next
set $n = 0
while ($it != $s && $n < 32)
  set $f = (mca_pml_ob1_recv_frag_t *) $it
  printf "frag[%d] %p hdr_type=0x%x\n", $n, $f, (unsigned int) $f->hdr.hdr_common.hdr_type
  printf "  as cid: cid_base=0x%lx cid_sub=0x%lx src_comm_index=%d src=%d\n", (unsigned long) $f->hdr.hdr_cid.hdr_cid.cid_base, (unsigned long) $f->hdr.hdr_cid.hdr_cid.cid_sub.u64, (int) $f->hdr.hdr_cid.hdr_src_comm_index, (int) $f->hdr.hdr_cid.hdr_src
  printf "  behind cid: type=0x%x ctx=%u src=%d tag=%d seq=%u\n", (unsigned int) $f->hdr.hdr_ext_match.hdr_match.hdr_common.hdr_type, (unsigned int) $f->hdr.hdr_ext_match.hdr_match.hdr_ctx, (int) $f->hdr.hdr_ext_match.hdr_match.hdr_src, (int) $f->hdr.hdr_ext_match.hdr_match.hdr_tag, (unsigned int) $f->hdr.hdr_ext_match.hdr_match.hdr_seq
  printf "  as match: ctx=%u src=%d tag=%d seq=%u\n", (unsigned int) $f->hdr.hdr_match.hdr_ctx, (int) $f->hdr.hdr_match.hdr_src, (int) $f->hdr.hdr_match.hdr_tag, (unsigned int) $f->hdr.hdr_match.hdr_seq
  set $it = (opal_list_item_t *) $it->opal_list_next
  set $n = $n + 1
end
printf "communicators_size=%d\n", ompi_mpi_communicators.size
set $i = 0
while ($i < ompi_mpi_communicators.size)
  set $c = (ompi_communicator_t *) ompi_mpi_communicators.addr[$i]
  if ($c != 0 && $c != (ompi_communicator_t *) 1)
    printf "comm[%d] %p c_index=%u cid_base=0x%lx cid_sub=0x%lx flags=0x%x pml_comm=%p\n", $i, $c, $c->c_index, (unsigned long) $c->c_contextid.cid_base, (unsigned long) $c->c_contextid.cid_sub.u64, $c->c_flags, $c->c_pml_comm
  end
  set $i = $i + 1
end
