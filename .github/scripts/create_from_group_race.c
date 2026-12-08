/*
 * MPI_Comm_create_from_group on one thread while a second thread calls
 * MPI_Comm_create on a duplicate of MPI_COMM_WORLD, both from the same group,
 * under MPI_THREAD_MULTIPLE.
 *
 * In each round every rank builds a fresh group of all ranks (the same members
 * in the same order on every rank) and releases two threads together:
 *   main thread:   MPI_Comm_create_from_group(group, "repro-<round>", ...)
 *   second thread: MPI_Comm_create(dup_of_world, group, ...)
 * Each thread then runs one MPI_Allreduce on its new communicator and frees it.
 * No communicator receives collectives from both threads, at most one
 * create_from_group is in flight per process, and every round's stringtag is
 * distinct, so the program is valid under MPI-4.1.
 *
 * Build and run (prints "round N ok" every 10 rounds and "PASS" at the end):
 *   mpicc -std=c11 -O2 -g -pthread create_from_group_race.c
 *   mpirun -n 4 --oversubscribe ./a.out [rounds, default 50]
 *
 * A run that stops printing has hung. On Open MPI 6.0.0rc4 (ob1) every rank of
 * such a run waits in ompi_comm_activate under ompi_comm_create_from_group.
 */
#define _POSIX_C_SOURCE 200809L
#include <mpi.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

static atomic_int ready, go;

/* Spins until *flag equals want, yielding now and then so that a machine with
 * fewer cores than threads still makes progress. */
static void wait_until(atomic_int *flag, int want) {
    for (unsigned spins = 1; atomic_load(flag) != want; spins++)
        if (spins % 256 == 0) sched_yield();
}

/* Runs one allreduce on *comm and frees it. True if *comm has the expected
 * size and rank and the allreduce sums to the size. */
static int use_and_free(MPI_Comm *comm, int size, int rank) {
    int n, r, one = 1, sum = 0;
    if (*comm == MPI_COMM_NULL) return 0;
    MPI_Comm_size(*comm, &n);
    MPI_Comm_rank(*comm, &r);
    MPI_Allreduce(&one, &sum, 1, MPI_INT, MPI_SUM, *comm);
    MPI_Comm_free(comm);
    return n == size && r == rank && sum == size;
}

struct second { MPI_Comm parent; MPI_Group group; int size, rank, ok; };

static void *second_thread(void *arg) {
    struct second *s = arg;
    MPI_Comm comm = MPI_COMM_NULL;
    atomic_fetch_add(&ready, 1);
    wait_until(&go, 1);
    MPI_Comm_create(s->parent, s->group, &comm);
    s->ok = use_and_free(&comm, s->size, s->rank);
    return NULL;
}

int main(int argc, char **argv) {
    int provided, rank, size, ok = 1;
    int rounds = argc > 1 ? atoi(argv[1]) : 50;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (provided < MPI_THREAD_MULTIPLE) {
        if (rank == 0) fprintf(stderr, "MPI_THREAD_MULTIPLE not provided\n");
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    MPI_Group world_group;
    MPI_Comm dup;
    MPI_Comm_group(MPI_COMM_WORLD, &world_group);
    MPI_Comm_dup(MPI_COMM_WORLD, &dup);
    int *members = malloc((size_t)size * sizeof *members);
    if (members == NULL) MPI_Abort(MPI_COMM_WORLD, 3);

    for (int round = 1; round <= rounds; round++) {
        /* All ranks in descending order from a start that moves each round. */
        int start = round % size, pos = -1;
        for (int i = 0; i < size; i++) {
            members[i] = (start + size - 1 - i) % size;
            if (members[i] == rank) pos = i;
        }
        MPI_Group group;
        MPI_Group_incl(world_group, size, members, &group);
        char tag[32];
        snprintf(tag, sizeof tag, "repro-%d", round);

        struct second s = { dup, group, size, pos, 0 };
        pthread_t thread;
        atomic_store(&ready, 0);
        atomic_store(&go, 0);
        if (pthread_create(&thread, NULL, second_thread, &s) != 0)
            MPI_Abort(MPI_COMM_WORLD, 3);
        atomic_fetch_add(&ready, 1);
        wait_until(&ready, 2);
        atomic_store(&go, 1);
        MPI_Comm comm = MPI_COMM_NULL;
        MPI_Comm_create_from_group(group, tag, MPI_INFO_NULL,
                                   MPI_ERRORS_ARE_FATAL, &comm);
        ok &= use_and_free(&comm, size, pos);
        pthread_join(thread, NULL);
        ok &= s.ok;
        MPI_Group_free(&group);

        if (round % 10 == 0 && rank == 0) {
            printf("round %d %s\n", round, ok ? "ok" : "wrong result");
            fflush(stdout);
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if (rank == 0) printf("%s\n", ok ? "PASS" : "FAIL");
    free(members);
    MPI_Comm_free(&dup);
    MPI_Group_free(&world_group);
    MPI_Finalize();
    return ok ? 0 : 1;
}
